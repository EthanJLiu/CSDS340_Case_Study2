"""Standalone activity classifier using rotation-invariant sensor features.

Train_2-informed model selection; fitting and class-prior estimation use only
the arrays supplied to predict_test. No external data or fitted models needed.
"""
import json

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SENSOR_NAMES = ("Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z")
ACTIVITY_LABELS = np.array([1, 2, 3, 4], dtype=np.int64)
RANDOM_STATE = 42
_EPS = 1e-12


SELECTED_CONFIG = {
    "models": [
        {
            "feature_set": "invariant",
            "kind": "extra_trees",
            "params": {
                "max_features": 1.0,
                "min_samples_leaf": 3,
                "n_estimators": 240,
            },
        },
        {
            "feature_set": "invariant",
            "kind": "svc",
            "params": {"C": 10.0},
        },
    ],
    "weights": [0.6, 0.4],
    "class_prior_power": 1.0,
    "postprocess": {"method": "viterbi", "penalty": 2.0},
}


def _validate_windows(data, name="data"):
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (60, 6):
        raise ValueError(f"{name} must have shape (n_examples, 60, 6).")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite readings.")
    return values


def _append_block(blocks, names, values, statistic, channel_names):
    blocks.append(np.asarray(values, dtype=np.float64))
    names.extend(f"{channel}:{statistic}" for channel in channel_names)


def _time_features(signals, channel_names):
    blocks, names = [], []
    mean = signals.mean(axis=1)
    centered = signals - mean[:, None, :]
    variance = np.mean(centered * centered, axis=1)
    std = np.sqrt(variance)
    quantiles = np.quantile(signals, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
    median = quantiles[2]
    differences = np.diff(signals, axis=1)
    scaled = np.divide(
        centered,
        std[:, None, :],
        out=np.zeros_like(centered),
        where=std[:, None, :] > _EPS,
    )
    stats = [
        ("mean", mean),
        ("std", std),
        ("min", signals.min(axis=1)),
        ("max", signals.max(axis=1)),
        ("q10", quantiles[0]),
        ("q25", quantiles[1]),
        ("median", median),
        ("q75", quantiles[3]),
        ("q90", quantiles[4]),
        ("iqr", quantiles[3] - quantiles[1]),
        ("mad", np.median(np.abs(signals - median[:, None, :]), axis=1)),
        ("rms", np.sqrt(np.mean(signals * signals, axis=1))),
        ("mean_abs", np.mean(np.abs(signals), axis=1)),
        ("range", np.ptp(signals, axis=1)),
        ("skewness", np.mean(scaled**3, axis=1)),
        ("excess_kurtosis", np.mean(scaled**4, axis=1) - 3.0),
        ("mean_abs_difference", np.mean(np.abs(differences), axis=1)),
        ("rms_difference", np.sqrt(np.mean(differences**2, axis=1))),
        ("max_abs_difference", np.max(np.abs(differences), axis=1)),
        (
            "centered_crossing_rate",
            np.mean(centered[:, 1:, :] * centered[:, :-1, :] < 0, axis=1),
        ),
        ("last_minus_first_third", signals[:, 40:, :].mean(axis=1)
         - signals[:, :20, :].mean(axis=1)),
    ]


    for lag in (1, 2, 5, 10):
        autocov = np.mean(centered[:, lag:, :] * centered[:, :-lag, :], axis=1)
        autocorr = np.divide(
            autocov, variance, out=np.zeros_like(autocov), where=variance > _EPS
        )
        stats.append((f"autocorrelation_lag{lag}", autocorr))
    time = np.arange(60, dtype=np.float64) - 29.5
    stats.append(("linear_slope", np.einsum("ntc,t->nc", centered, time)
                  / np.sum(time**2)))
    for name, values in stats:
        _append_block(blocks, names, values, name, channel_names)
    return blocks, names


def _spectral_features(signals, channel_names):
    blocks, names = [], []
    centered = signals - signals.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1)[:, 1:, :]) ** 2 / 60.0
    total_power = power.sum(axis=1)
    relative = np.divide(
        power, total_power[:, None, :], out=np.zeros_like(power),
        where=total_power[:, None, :] > _EPS,
    )
    frequencies = np.fft.rfftfreq(60, d=1.0)[1:]
    centroid = np.sum(relative * frequencies[None, :, None], axis=1)
    entropy = -np.sum(relative * np.log(np.maximum(relative, _EPS)), axis=1)
    dominant = frequencies[power.argmax(axis=1)]
    dominant = np.where(total_power > _EPS, dominant, 0.0)
    rolloff_index = np.argmax(np.cumsum(relative, axis=1) >= 0.85, axis=1)
    rolloff = np.where(total_power > _EPS, frequencies[rolloff_index], 0.0)
    flatness = np.exp(np.mean(np.log(power + _EPS), axis=1)) / (
        np.mean(power, axis=1) + _EPS
    )
    flatness = np.where(total_power > _EPS, flatness, 0.0)
    stats = [
        ("log_spectral_power", np.log1p(total_power)),
        ("spectral_centroid_hz", centroid),
        ("dominant_frequency_hz", dominant),
        ("spectral_entropy", entropy / np.log(power.shape[1])),
        ("spectral_flatness", flatness),
        ("spectral_peak_fraction", relative.max(axis=1)),
        ("spectral_rolloff85_hz", rolloff),
        ("spectral_spread_hz", np.sqrt(np.sum(
            relative * (frequencies[None, :, None] - centroid[:, None, :]) ** 2,
            axis=1,
        ))),
    ]


    bands = [
        ("low_0_to_0.1hz", frequencies <= 0.1),
        ("mid_0.1_to_0.25hz", (frequencies > 0.1) & (frequencies <= 0.25)),
        ("high_0.25_to_0.5hz", frequencies > 0.25),
    ]
    for band_name, mask in bands:
        stats.append((f"{band_name}_fraction", relative[:, mask, :].sum(axis=1)))
        stats.append((f"{band_name}_log_power", np.log1p(power[:, mask, :].sum(axis=1))))
    for name, values in stats:
        _append_block(blocks, names, values, name, channel_names)
    return blocks, names


def _cross_axis_features(data):
    blocks, names = [], []
    centered = data - data.mean(axis=1, keepdims=True)
    covariance = np.einsum("nti,ntj->nij", centered, centered) / 60.0
    std = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    for left in range(6):
        for right in range(left + 1, 6):
            values = covariance[:, left, right]
            denominator = std[:, left] * std[:, right]
            correlation = np.divide(
                values, denominator, out=np.zeros_like(values), where=denominator > _EPS
            )
            blocks.extend((values[:, None], correlation[:, None]))
            names.extend((f"{SENSOR_NAMES[left]}_{SENSOR_NAMES[right]}:covariance",
                          f"{SENSOR_NAMES[left]}_{SENSOR_NAMES[right]}:correlation"))
    return blocks, names


def _rotation_invariant_features(data, include_spectral=True):
    blocks, names = [], []
    magnitudes = []
    magnitude_names = []
    for start, name in ((0, "Acc"), (3, "Gyr")):
        triad = data[:, :, start:start + 3]
        means = triad.mean(axis=1)
        centered = triad - means[:, None, :]
        magnitudes.extend((np.linalg.norm(triad, axis=2),
                           np.linalg.norm(centered, axis=2)))
        magnitude_names.extend((f"{name}_magnitude", f"{name}_centered_magnitude"))
        covariance = np.einsum("nti,ntj->nij", centered, centered) / 60.0
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
        total = eigenvalues.sum(axis=1, keepdims=True)
        fractions = np.divide(
            eigenvalues, total, out=np.zeros_like(eigenvalues), where=total > _EPS
        )
        blocks.extend((eigenvalues, fractions, np.linalg.norm(means, axis=1)[:, None]))
        names.extend([f"{name}:covariance_eigenvalue{i}" for i in range(3)])
        names.extend([f"{name}:covariance_eigenfraction{i}" for i in range(3)])
        names.append(f"{name}:mean_vector_norm")
    magnitude_signals = np.stack(magnitudes, axis=2)
    stat_blocks, stat_names = _time_features(magnitude_signals, magnitude_names)
    if not include_spectral:
        return blocks + stat_blocks, names + stat_names
    fft_blocks, fft_names = _spectral_features(magnitude_signals, magnitude_names)
    return blocks + stat_blocks + fft_blocks, names + stat_names + fft_names


def _compact_invariant_features(data):
    blocks, names = _rotation_invariant_features(data, include_spectral=False)
    statistics = {"mean", "std", "q10", "q90", "median", "rms", "mean_abs_difference"}
    keep = [index for index, name in enumerate(names)
            if (":covariance_eigenvalue" in name or name.endswith(":mean_vector_norm")
                or ("_magnitude:" in name and name.rsplit(":", 1)[1] in statistics))]
    return [np.concatenate(blocks, axis=1)[:, keep]], [names[index] for index in keep]


def _extract_feature_blocks(data, feature_set):
    if feature_set == "baseline":
        return [data.mean(axis=1), data.std(axis=1)], [
            f"{channel}:{stat}" for stat in ("mean", "std") for channel in SENSOR_NAMES
        ]
    if feature_set == "invariant":
        return _rotation_invariant_features(data)
    if feature_set == "invariant_stats":
        return _rotation_invariant_features(data, include_spectral=False)
    if feature_set == "compact":
        return _compact_invariant_features(data)
    if feature_set not in {"stats", "spectral", "rich"}:
        raise ValueError("feature_set must be baseline, stats, spectral, rich, invariant, "
                         "invariant_stats, or compact.")
    magnitudes = np.stack((np.linalg.norm(data[:, :, :3], axis=2),
                           np.linalg.norm(data[:, :, 3:], axis=2)), axis=2)
    signals = np.concatenate((data, magnitudes), axis=2)
    channel_names = SENSOR_NAMES + ("Acc_magnitude", "Gyr_magnitude")
    if feature_set == "spectral":
        blocks, names = _extract_feature_blocks(data, "baseline")
        fft_blocks, fft_names = _spectral_features(signals, channel_names)
        return blocks + fft_blocks, names + fft_names
    blocks, names = _time_features(signals, channel_names)
    cross_blocks, cross_names = _cross_axis_features(data)
    blocks += cross_blocks
    names += cross_names


    for start, name in ((0, "Acc"), (3, "Gyr")):
        triad = data[:, :, start:start + 3]
        means = triad.mean(axis=1)
        centered = triad - means[:, None, :]
        covariance = np.einsum("nti,ntj->nij", centered, centered) / 60.0
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
        blocks.extend((eigenvalues, np.linalg.norm(means, axis=1)[:, None]))
        names.extend([f"{name}:covariance_eigenvalue{i}" for i in range(3)])
        names.append(f"{name}:mean_vector_norm")
    if feature_set == "rich":
        fft_blocks, fft_names = _spectral_features(signals, channel_names)
        blocks += fft_blocks
        names += fft_names
    return blocks, names


def extract_features(data, feature_set="rich"):
    values = _validate_windows(data)
    if values.shape[0] == 0:
        return np.empty((0, len(feature_names(feature_set))), dtype=np.float64)
    blocks, _ = _extract_feature_blocks(values, feature_set)
    features = np.concatenate(blocks, axis=1)


    return np.nan_to_num(features, nan=0.0, posinf=1e12, neginf=-1e12)


def feature_names(feature_set="rich"):
    return _extract_feature_blocks(np.zeros((1, 60, 6)), feature_set)[1]


def _augmentation_spec(spec=None):
    if spec is None:
        spec = {"method": "none"}
    if not isinstance(spec, dict):
        raise ValueError("augmentation must be a dictionary or None.")
    if set(spec) - {"method", "copies"}:
        raise ValueError("augmentation accepts only method and copies.")
    method = spec.get("method", "none")
    if method not in {"none", "mild", "rotation", "mixed"}:
        raise ValueError("augmentation method must be none, mild, rotation, or mixed.")
    copies = spec.get("copies", 1)
    if isinstance(copies, bool) or copies not in (1, 2):
        raise ValueError("augmentation copies must be 1 or 2.")
    return {"method": method, "copies": 0 if method == "none" else int(copies)}


def _rotate_windows(values, random, max_degrees=20.0):
    axes = random.normal(size=(len(values), 3))
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), _EPS)
    angles = random.uniform(-max_degrees, max_degrees, len(values)) * np.pi / 180.0
    cross = np.zeros((len(values), 3, 3), dtype=np.float64)
    cross[:, 0, 1], cross[:, 0, 2] = -axes[:, 2], axes[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = axes[:, 2], -axes[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -axes[:, 1], axes[:, 0]
    rotations = (np.cos(angles)[:, None, None] * np.eye(3)
                 + (1.0 - np.cos(angles))[:, None, None]
                 * axes[:, :, None] * axes[:, None, :]
                 + np.sin(angles)[:, None, None] * cross)
    result = np.empty_like(values)
    for start in (0, 3):
        result[:, :, start:start + 3] = np.einsum(
            "ntc,ncd->ntd", values[:, :, start:start + 3], rotations
        )
    return result


def augment_training_data(train_data, train_labels, spec=None, seed=RANDOM_STATE):
    values = _validate_windows(train_data, "train_data")
    labels = np.asarray(train_labels)
    if labels.ndim != 1 or len(labels) != len(values) or len(labels) == 0:
        raise ValueError("train_labels must be a nonempty vector matching train_data.")
    if not np.isin(labels, ACTIVITY_LABELS).all():
        raise ValueError("train_labels must contain only activity labels 1,2,3,4.")
    settings = _augmentation_spec(spec)
    if settings["method"] == "none":
        return values, labels.astype(np.int64, copy=False)
    random = np.random.default_rng(seed)


    flattened = values.reshape(-1, 6)
    q10, q90 = np.quantile(flattened, [0.1, 0.9], axis=0)
    robust_scale = (q90 - q10) / 2.5631031311
    scale = np.where(robust_scale > _EPS, robust_scale, np.std(flattened, axis=0))
    scale = np.maximum(scale, 1e-8)
    copies = [values]
    for _ in range(settings["copies"]):
        augmented = values.copy()
        if settings["method"] in {"rotation", "mixed"}:
            augmented = _rotate_windows(augmented, random)
        if settings["method"] in {"mild", "mixed"}:
            gains = np.repeat(random.uniform(0.9, 1.1, size=(len(values), 1, 2)), 3, axis=2)
            augmented *= gains
            augmented += random.normal(size=augmented.shape) * (0.005 * scale)
        if settings["method"] == "mixed":
            augmented += random.uniform(-0.005, 0.005, size=(len(values), 1, 6)) * scale
        copies.append(augmented)
    return np.concatenate(copies, axis=0), np.tile(labels.astype(np.int64), len(copies))


def model_features(train_data, train_labels, test_data, spec):
    feature_set = spec.get("feature_set", "rich")
    augmented, labels = augment_training_data(
        train_data, train_labels, spec.get("augmentation"), seed=RANDOM_STATE
    )
    return (extract_features(augmented, feature_set), labels,
            extract_features(test_data, feature_set))


def make_estimator(spec):
    kind = spec["kind"]
    params = dict(spec.get("params", {}))
    if kind == "extra_trees":
        defaults = dict(n_estimators=400, min_samples_leaf=2, max_features=1.0,
                        n_jobs=2, random_state=RANDOM_STATE)
        defaults.update(params)
        return ExtraTreesClassifier(**defaults)
    if kind == "random_forest":
        defaults = dict(n_estimators=400, min_samples_leaf=2, max_features="sqrt",
                        n_jobs=2, random_state=RANDOM_STATE)
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    if kind == "hist_gradient_boosting":
        defaults = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                        l2_regularization=1.0, early_stopping=False,
                        random_state=RANDOM_STATE)
        defaults.update(params)
        return HistGradientBoostingClassifier(**defaults)
    if kind == "gradient_boosting":
        defaults = dict(n_estimators=200, learning_rate=0.06, max_depth=3,
                        random_state=RANDOM_STATE)
        defaults.update(params)
        return GradientBoostingClassifier(**defaults)
    if kind == "svc":


        defaults = dict(C=10.0, kernel="rbf", gamma="scale", probability=False,
                        decision_function_shape="ovr", cache_size=512,
                        random_state=RANDOM_STATE)
        defaults.update(params)
        estimator = SVC(**defaults)
    elif kind in {"logistic", "baseline_logistic"}:
        if kind == "baseline_logistic":
            defaults = dict(solver="saga", l1_ratio=0.9, penalty="elasticnet",
                            C=1.0, max_iter=10000, random_state=RANDOM_STATE)
        else:
            defaults = dict(C=1.0, max_iter=3000, random_state=RANDOM_STATE)
        defaults.update(params)
        estimator = LogisticRegression(**defaults)
    elif kind == "knn":
        defaults = dict(n_neighbors=9, weights="distance", n_jobs=2)
        defaults.update(params)
        estimator = KNeighborsClassifier(**defaults)
    elif kind == "lda":
        defaults = dict(solver="lsqr", shrinkage="auto")
        defaults.update(params)
        estimator = LinearDiscriminantAnalysis(**defaults)
    elif kind == "qda":
        defaults = dict(reg_param=0.1)


        if "solver" in QuadraticDiscriminantAnalysis().get_params():
            defaults.update(solver="eigen", shrinkage="auto")
        defaults.update(params)
        estimator = QuadraticDiscriminantAnalysis(**defaults)
    elif kind == "mlp":
        defaults = dict(hidden_layer_sizes=(128, 64), alpha=0.01, max_iter=400,
                        early_stopping=False, random_state=RANDOM_STATE)
        defaults.update(params)
        estimator = MLPClassifier(**defaults)
    elif kind == "gaussian_nb":
        estimator = GaussianNB(**params)
    else:
        raise ValueError(f"Unknown model kind: {kind!r}")
    return make_pipeline(StandardScaler(), estimator)


def aligned_predict_proba(estimator, features):
    if len(features) == 0:
        return np.empty((0, 4), dtype=np.float64)
    if hasattr(estimator, "predict_proba"):
        raw = estimator.predict_proba(features)
    else:
        scores = estimator.decision_function(features)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        scores = scores - scores.max(axis=1, keepdims=True)
        raw = np.exp(scores)
        raw /= raw.sum(axis=1, keepdims=True)
    result = np.zeros((len(features), 4), dtype=np.float64)
    for column, label in enumerate(estimator.classes_):
        label = int(label)
        if label not in (1, 2, 3, 4):
            raise ValueError("The estimator has a class outside labels 1,2,3,4.")
        result[:, label - 1] = raw[:, column]
    return result


def _normalize_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 4:
        raise ValueError("Probabilities must have shape (n_examples, 4).")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Probabilities must be finite and nonnegative.")
    total = probabilities.sum(axis=1, keepdims=True)
    return np.divide(probabilities, total, out=np.full_like(probabilities, 0.25),
                     where=total > 0)


def adjust_class_priors(probabilities, train_labels, power=1.0):
    """Reweight class scores using smoothed training frequencies only.

    These are decision weights, not calibrated probability estimates. Laplace
    smoothing keeps the adjustment finite when a training class is absent.
    """
    power = float(power)
    if not np.isfinite(power) or power < 0:
        raise ValueError("Class-prior power must be finite and nonnegative.")
    probabilities = _normalize_probabilities(probabilities)
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=5)[1:5]
    priors = (counts + 1.0) / (counts.sum() + 4.0)
    return _normalize_probabilities(probabilities / priors[None, :] ** power)


def postprocess_proba(probabilities, spec=None):
    spec = {"method": "none"} if spec is None else spec
    probabilities = _normalize_probabilities(probabilities)
    if len(probabilities) == 0:
        return probabilities
    method = spec.get("method", "none")
    if method == "none":
        return probabilities
    if method in {"mean", "median"}:
        width = int(spec.get("width", 3))
        if width < 1 or width % 2 != 1:
            raise ValueError("Smoothing width must be a positive odd integer.")
        if method == "mean":
            smoothed = uniform_filter1d(probabilities, size=width, axis=0, mode="nearest")
            smoothed = np.maximum(smoothed, 0.0)
        else:
            smoothed = median_filter(probabilities, size=(width, 1), mode="nearest")
        empty_rows = smoothed.sum(axis=1) <= 0
        smoothed[empty_rows] = probabilities[empty_rows]
        return _normalize_probabilities(smoothed)
    if method == "viterbi":
        penalty = float(spec.get("penalty", 1.0))
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("The switch penalty must be finite and nonnegative.")
        emissions = np.log(np.maximum(probabilities, _EPS))
        backpointers = np.empty((len(probabilities), 4), dtype=np.int8)
        score = emissions[0].copy()
        switch_cost = penalty * (1.0 - np.eye(4))
        for row in range(1, len(probabilities)):
            candidates = score[:, None] - switch_cost
            parents = candidates.argmax(axis=0)
            backpointers[row] = parents
            score = candidates[parents, np.arange(4)] + emissions[row]
        path = np.empty(len(probabilities), dtype=np.int64)
        path[-1] = score.argmax()
        for row in range(len(probabilities) - 1, 0, -1):
            path[row - 1] = backpointers[row, path[row]]
        return np.eye(4, dtype=np.float64)[path]
    raise ValueError(f"Unknown postprocessing method: {method!r}")


def predict_test(train_data, train_labels, test_data):
    train_data = _validate_windows(train_data, "train_data")
    test_data = _validate_windows(test_data, "test_data")
    labels = np.asarray(train_labels)
    if labels.ndim != 1 or len(labels) != len(train_data) or len(labels) == 0:
        raise ValueError("train_labels must be a nonempty vector matching train_data.")
    if not np.isin(labels, ACTIVITY_LABELS).all():
        raise ValueError("train_labels must contain only activity labels 1,2,3,4.")
    labels = labels.astype(np.int64)
    if len(test_data) == 0:
        return np.empty(0, dtype=np.int64)
    present_classes = np.unique(labels)
    if len(present_classes) == 1:
        return np.full(len(test_data), present_classes[0], dtype=np.int64)
    specs = SELECTED_CONFIG["models"]
    weights = np.asarray(SELECTED_CONFIG.get("weights", np.ones(len(specs))), dtype=float)
    if (len(specs) == 0 or weights.shape != (len(specs),)
            or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("The selected model ensemble has invalid weights.")
    weights = weights / weights.sum()
    feature_cache = {}
    probabilities = np.zeros((len(test_data), 4), dtype=np.float64)
    for spec, weight in zip(specs, weights):
        if weight == 0:
            continue
        feature_set = spec.get("feature_set", "rich")
        augmentation_key = json.dumps(_augmentation_spec(spec.get("augmentation")), sort_keys=True)
        cache_key = (feature_set, augmentation_key)
        if cache_key not in feature_cache:
            feature_cache[cache_key] = model_features(train_data, labels, test_data, spec)
        train_features, fit_labels, test_features = feature_cache[cache_key]
        estimator = make_estimator(spec)
        estimator.fit(train_features, fit_labels)
        probabilities += weight * aligned_predict_proba(estimator, test_features)
    probabilities = adjust_class_priors(
        probabilities, labels, SELECTED_CONFIG.get("class_prior_power", 0.0)
    )
    probabilities = postprocess_proba(probabilities, SELECTED_CONFIG.get("postprocess"))
    return ACTIVITY_LABELS[probabilities.argmax(axis=1)]


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description="Evaluate the selected activity classifier on an ordered local holdout.")
    parser.add_argument("--dataset", type=Path,
                        default=Path(__file__).resolve().with_name("Train_1"),
                        help="Folder containing six sensor CSVs and one labels_*.csv.")
    parser.add_argument("--train-size", type=int, default=3512,
                        help="Train on this prefix and evaluate the remaining suffix.")
    args = parser.parse_args()
    try:
        if not args.dataset.is_dir():
            raise ValueError("--dataset must be a folder containing seven CSV files.")
        label_files = sorted(args.dataset.glob("labels_*.csv"))
        if len(label_files) != 1:
            raise ValueError("The dataset folder must contain exactly one labels_*.csv file.")
        suffix = label_files[0].name[len("labels"):]
        sensor_names = ("Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z")
        channels = [np.loadtxt(args.dataset / f"{name}{suffix}", delimiter=",", ndmin=2)
                    for name in sensor_names]
        data = _validate_windows(np.stack(channels, axis=2), "X")
        labels = np.loadtxt(label_files[0], delimiter=",", ndmin=1)
        if labels.ndim != 1 or len(labels) != len(data):
            raise ValueError("y must be a one-dimensional label vector matching X.")
        if not np.isin(labels, ACTIVITY_LABELS).all():
            raise ValueError("y must contain only activity labels 1,2,3,4.")
        labels = labels.astype(np.int64)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if not 0 < args.train_size < len(labels):
        parser.error("--train-size must leave nonempty training and validation partitions.")
    with threadpool_limits(limits=1):
        predictions = predict_test(data[:args.train_size], labels[:args.train_size],
                                   data[args.train_size:])
    truth = labels[args.train_size:]
    print("Local chronological holdout; the default Train_1 suffix was previously disclosed.")
    print(f"Training windows: {args.train_size}; evaluation windows: {len(truth)}")
    print(f"Micro F1: {f1_score(truth, predictions, average='micro'):.6f}")
    print(f"Macro F1: {f1_score(truth, predictions, average='macro', labels=ACTIVITY_LABELS, zero_division=0):.6f}")
    print(classification_report(truth, predictions, labels=ACTIVITY_LABELS,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; labels 1,2,3,4):")
    print(confusion_matrix(truth, predictions, labels=ACTIVITY_LABELS))
