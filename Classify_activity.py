"""CSDS 340 Case Study 2 -- Human Activity Recognition.

Canvas entry point: predict_test(train_data, train_labels, test_data).
Local validation: python Classify_activity.py Train_1.zip --all-splits
Requires NumPy and scikit-learn (plus its threadpoolctl dependency).
"""


def predict_test(train_data, train_labels, test_data):
    import numpy as np
    from sklearn.ensemble import (
        ExtraTreesClassifier, RandomForestClassifier,
        HistGradientBoostingClassifier,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits

    def extract_features(data):
        """Return 201 full features and 32 motion-focused features per frame."""
        x = np.asarray(data, dtype=float)
        if x.ndim != 3 or x.shape[1:] != (60, 6):
            raise ValueError('Expected sensor data with shape (N, 60, 6).')
        x = np.where(np.isfinite(x), x, 0.0)
        acc, gyr = x[:, :, :3], x[:, :, 3:]

        # Add acceleration and gyroscope vector magnitudes, which do not
        # depend on the orientation of the phone's coordinate axes.
        magnitudes = np.stack((np.linalg.norm(acc, axis=2),
                               np.linalg.norm(gyr, axis=2)), axis=2)
        z = np.concatenate((x, magnitudes), axis=2)
        mean = z.mean(axis=1)
        std = z.std(axis=1)
        centered = z - mean[:, None, :]
        diff = np.diff(z, axis=1)
        q = np.quantile(z, [0.05, 0.25, 0.50, 0.75, 0.95], axis=1)
        rms = np.sqrt(np.mean(z * z, axis=1))
        mean_diff = np.mean(np.abs(diff), axis=1)
        iqr = q[3] - q[1]

        # Time-domain statistics and motion intensity (14 x 8 features).
        blocks = [mean, std, rms, mean_diff, diff.std(axis=1), q[2], iqr,
                  q[4] - q[0], q[0], q[4], z.min(axis=1), z.max(axis=1),
                  np.mean(np.abs(centered), axis=1),
                  np.mean((centered / (std[:, None, :] + 1e-10)) ** 4,
                          axis=1)]

        # Autocorrelation at lags 1, 2 and 5 seconds (3 x 8).
        for lag in (1, 2, 5):
            ac = np.mean(centered[:, lag:] * centered[:, :-lag], axis=1)
            blocks.append(ac / (std ** 2 + 1e-12))

        # FFT features (7 x 8). Sampling is only 1 Hz, so these represent
        # low-frequency fluctuations, not a direct estimate of gait cadence.
        power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
        power = power[:, 1:, :]  # Remove DC component.
        normalized = power / (power.sum(axis=1, keepdims=True) + 1e-12)
        freq = np.fft.rfftfreq(60, d=1.0)[1:]
        blocks.extend([
            np.sum(normalized * freq[None, :, None], axis=1),
            -np.sum(normalized * np.log(normalized + 1e-12), axis=1),
            freq[power.argmax(axis=1)],
        ])
        for low, high in ((0, .08), (.08, .20), (.20, .35), (.35, .51)):
            mask = (freq >= low) & (freq < high)
            blocks.append(normalized[:, mask, :].sum(axis=1))

        # Correlation between axes of each sensor (6 features).
        for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)):
            cov = np.mean(centered[:, :, i] * centered[:, :, j], axis=1)
            corr = cov / (std[:, i] * std[:, j] + 1e-12)
            blocks.append(corr[:, None])

        # Approximate gravity direction using mean acceleration. Measure
        # motion parallel and perpendicular to that direction (3 features).
        direction = acc.mean(axis=1)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12
        parallel = np.sum(acc * direction[:, None, :], axis=2)
        perpendicular = np.sqrt(np.maximum(
            0, np.sum(acc ** 2, axis=2) - parallel ** 2))
        blocks.extend([parallel.std(axis=1)[:, None],
                       perpendicular.mean(axis=1)[:, None],
                       perpendicular.std(axis=1)[:, None]])
        full = np.concatenate(blocks, axis=1)

        # A smaller feature set emphasizes orientation and motion intensity.
        # Logs compress the large dynamic range between rest and running.
        motion = np.concatenate([
            mean[:, :3], np.log(std + 1e-5), np.log(mean_diff + 1e-5),
            np.log(rms[:, 3:] + 1e-5), np.log(iqr + 1e-5)
        ], axis=1)
        return full, motion

    def svm_scores(x_train, x_test, y, use_asinh=False):
        """RBF SVM with deterministic margin-to-score conversion.

        SVC(probability=True) performs internal cross-validation. Avoid it:
        instead convert one-vs-one margins to normalized class scores using
        a fixed sigmoid scale. These are not calibrated probabilities.
        """
        if use_asinh:
            # Compress highly skewed features, preserving their signs.
            scale = np.median(np.abs(x_train), axis=0) + 1e-8
            x_train = np.arcsinh(x_train / scale)
            x_test = np.arcsinh(x_test / scale)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
        model = SVC(C=8, gamma='scale', kernel='rbf', probability=False,
                    decision_function_shape='ovo', random_state=42)
        model.fit(x_train, y)
        margins = model.decision_function(x_test)
        k = len(model.classes_)
        if k == 2:
            # For binary SVC, positive margins favor the second class.
            v = 2.0 * np.asarray(margins).reshape(-1)
            log_scores = np.column_stack((-np.logaddexp(0, v),
                                          -np.logaddexp(0, -v)))
        else:
            # In multiclass one-vs-one SVC, a positive margin favors
            # the first class in each pair. Sum log-sigmoid scores.
            log_scores = np.zeros((len(x_test), k))
            pair = 0
            for i in range(k):
                for j in range(i + 1, k):
                    v = 2.0 * margins[:, pair]
                    log_scores[:, i] -= np.logaddexp(0, -v)
                    log_scores[:, j] -= np.logaddexp(0, v)
                    pair += 1
        scores = np.exp(log_scores - log_scores.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)

    def decode_sequence(probabilities, y, k):
        """HMM-inspired Viterbi decoding using training label transitions."""
        # Add pseudocounts so even unseen transitions remain possible.
        counts = np.full((k, k), 0.5)
        np.add.at(counts, (y[:-1], y[1:]), 1)
        transitions = counts / counts.sum(axis=1, keepdims=True)
        prior = np.bincount(y, minlength=k) / len(y)

        # Partial prior correction prevents frequent classes dominating.
        # With imperfect classifier scores this is a sequence-scoring
        # heuristic, not a fully calibrated generative HMM.
        emission = np.log(np.maximum(probabilities, 1e-9)) - 0.5 * np.log(prior)
        log_transition = np.log(transitions)  # transition strength = 1.0
        n = len(probabilities)
        previous = np.log(prior) + emission[0]
        back = np.zeros((n, k), dtype=int)
        for t in range(1, n):
            candidate = previous[:, None] + log_transition
            back[t] = candidate.argmax(axis=0)
            previous = candidate.max(axis=0) + emission[t]
        path = np.empty(n, dtype=int)
        path[-1] = previous.argmax()
        for t in range(n - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path

    labels = np.asarray(train_labels).ravel()
    if len(train_data) != len(labels) or len(labels) == 0:
        raise ValueError('Training data and labels must have equal, nonzero length.')
    if len(test_data) == 0:
        return np.empty(0, dtype=labels.dtype)
    classes, y = np.unique(labels, return_inverse=True)
    if len(classes) == 1:
        return np.full(len(test_data), classes[0], dtype=labels.dtype)

    full_train, motion_train = extract_features(train_data)
    full_test, motion_test = extract_features(test_data)

    # All transformations and classifier parameters are learned from
    # training data only; no test labels are ever supplied or accessed.
    probabilities = np.zeros((len(test_data), len(classes)))
    models = [
        ExtraTreesClassifier(n_estimators=120, min_samples_leaf=2,
                             max_features=0.5, n_jobs=4, random_state=42),
        RandomForestClassifier(n_estimators=120, min_samples_leaf=3,
                               max_features='sqrt', n_jobs=4, random_state=42),
        HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                       learning_rate=0.075,
                                       l2_regularization=3,
                                       early_stopping=False, random_state=42),
    ]
    # Keep BLAS/OpenMP resource usage bounded on the grading machine.
    with threadpool_limits(limits=2):
        for model in models:
            model.fit(full_train, y)
            probabilities += 0.20 * model.predict_proba(full_test)
        probabilities += 0.25 * svm_scores(motion_train, motion_test, y)
        probabilities += 0.15 * svm_scores(full_train, full_test, y,
                                            use_asinh=True)

    # Offline decoding across the ordered test frames is explicitly allowed.
    # No assumed continuity between the last training and first test frame.
    predicted_indices = decode_sequence(probabilities, y, len(classes))
    return classes[predicted_indices]


if __name__ == '__main__':
    # Local validation only; importing predict_test does not execute this.
    import argparse
    import zipfile
    from pathlib import Path
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import f1_score, confusion_matrix, classification_report
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description='Chronological HAR validation')
    parser.add_argument('data', nargs='?', default='.',
                        help='Folder containing CSV files, or Train_1.zip')
    parser.add_argument('--all-splits', action='store_true',
                        help='Run all three chronological holdouts')
    args = parser.parse_args()
    source = Path(args.data)
    sensor_names = ['Acc_x', 'Acc_y', 'Acc_z', 'Gyr_x', 'Gyr_y', 'Gyr_z']

    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            names = {Path(name).name: name for name in archive.namelist()
                     if not name.endswith('/')}
            with archive.open(names['labels_train_1.csv']) as file:
                labels = np.loadtxt(file, dtype=int).ravel()
            arrays = []
            for sensor in sensor_names:
                with archive.open(names[sensor + '_train_1.csv']) as file:
                    arrays.append(np.loadtxt(file, delimiter=','))
            data = np.stack(arrays, axis=2)
    else:
        labels = np.loadtxt(source / 'labels_train_1.csv', dtype=int).ravel()
        data = np.stack([np.loadtxt(source / (s + '_train_1.csv'), delimiter=',')
                         for s in sensor_names], axis=2)

    # Professor's train_end_index = 3511 (inclusive). No random splits.
    splits = [(3512, len(labels))]
    if args.all_splits:
        splits = [(1500, 2500), (2500, 3512)] + splits
    baseline_features = np.hstack((data.mean(axis=1), data.std(axis=1)))
    for a, b in splits:
        if not 0 < a < b <= len(labels):
            raise ValueError('This validation split requires the full Train 1 dataset.')
        train_y, test_y = labels[:a], labels[a:b]
        baseline = make_pipeline(StandardScaler(), LogisticRegression(
            penalty='elasticnet', solver='saga', max_iter=10000,
            C=1, l1_ratio=0.9, random_state=42))
        with threadpool_limits(limits=2):
            baseline.fit(baseline_features[:a], train_y)
        base_pred = baseline.predict(baseline_features[a:b])
        pred = predict_test(data[:a], train_y, data[a:b])
        print(f'\nTrain rows [0, {a}); validation rows [{a}, {b})')
        for name, outputs in [('Professor baseline (seeded)', base_pred),
                              ('Proposed classifier', pred)]:
            print(f'{name}:')
            print(f'  Micro F1: {f1_score(test_y, outputs, average="micro"):.6f}')
            print(f'  Macro F1: {f1_score(test_y, outputs, average="macro"):.6f}')
        print('Confusion matrix (rows=true, columns=predicted; labels 1,2,3,4):')
        print(confusion_matrix(test_y, pred, labels=[1, 2, 3, 4]))
        print(classification_report(test_y, pred, labels=[1, 2, 3, 4],
                                    digits=4, zero_division=0))
