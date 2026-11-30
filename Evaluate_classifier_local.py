"""Local adaptation of the supplied Evaluate_classifier.py.
Uses a chronological holdout from Train 1 instead of requiring Train 2.
Keep the original evaluator unchanged for official testing.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from Classify_activity import predict_test


def load_train_1(source):
    sensor_names = ['Acc_x', 'Acc_y', 'Acc_z', 'Gyr_x', 'Gyr_y', 'Gyr_z']
    source = Path(source)
    labels = np.loadtxt(source / 'labels_train_1.csv', dtype=int).ravel()
    axes = [np.loadtxt(source / (s + '_train_1.csv'), delimiter=',')
            for s in sensor_names]
    data = np.stack(axes, axis=2)
    if data.shape != (len(labels), 60, 6):
        raise ValueError(f'Unexpected dataset shape: {data.shape}')
    return data, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', nargs='?', default=str(Path(__file__).resolve().parent),
                        help='Directory containing the seven Train 1 CSV files')
    parser.add_argument('--all-splits', action='store_true',
                        help='Run three expanding-window holdouts')
    parser.add_argument('--no-plot', action='store_true', help='Skip interactive plots')
    args = parser.parse_args()
    data, labels = load_train_1(args.data)
    splits = [(3512, len(labels))]  # professor: train_end_index = 3511 inclusive
    if args.all_splits:
        splits = [(1500, 2500), (2500, 3512)] + splits

    for a, b in splits:
        if not 0 < a < b <= len(labels):
            raise ValueError('The selected split requires the full Train 1 dataset.')
        train_data, train_labels = data[:a], labels[:a]
        test_data, test_labels = data[a:b], labels[a:b]
        print(f'\nTraining: rows {0}–{a-1} ({a} samples)', flush=True)
        print(f'Validation: rows {a}–{b-1} ({b-a} samples)', flush=True)
        # Validation labels are used only AFTER predictions are generated.
        test_outputs = np.asarray(predict_test(train_data, train_labels, test_data))
        if test_outputs.shape != test_labels.shape:
            raise ValueError(f'Expected predictions of shape {test_labels.shape}, got {test_outputs.shape}')
        print(f'Micro-averaged F1 score: {f1_score(test_labels, test_outputs, average="micro"):.6f}')
        print(f'Macro-averaged F1 score: {f1_score(test_labels, test_outputs, average="macro"):.6f}')
        print('\nConfusion matrix (rows: actual; columns: predicted; order: 1, 2, 3, 4):')
        print(confusion_matrix(test_labels, test_outputs, labels=[1, 2, 3, 4]))
        print(classification_report(test_labels, test_outputs, labels=[1, 2, 3, 4],
                                    digits=4, zero_division=0))

        if not args.no_plot:
            import matplotlib.pyplot as plt
            t = np.arange(a, b)
            fig, ax = plt.subplots(2, 1, sharex=True, figsize=(11, 5))
            ax[0].plot(t, test_labels, 'b.', markersize=3)
            ax[0].set_ylabel('Target')
            ax[1].plot(t, test_outputs, 'r.', markersize=3)
            ax[1].set_ylabel('Predicted target')
            ax[1].set_xlabel('Time window (original row index)')
            for axis in ax:
                axis.set_yticks([1, 2, 3, 4])
            fig.suptitle(f'Chronological holdout: rows {a}–{b-1}')
            fig.tight_layout()
    if not args.no_plot:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == '__main__':
    main()
