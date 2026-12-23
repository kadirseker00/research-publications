"""Illustrate segment vs record splitting on synthetic IDs. No ECG data required.

Run: python -m pip install scikit-learn
     python split_demo.py

This standalone teaching example does not train a model or reproduce scores.
"""
from sklearn.model_selection import GroupShuffleSplit


def compare_splits(rows):
    """Return row indices for two partitions of (class, record_id) pairs."""
    train, test = [], []
    for label in sorted({label for label, _ in rows}):
        indices = [i for i, (name, _) in enumerate(rows) if name == label]
        cutoff = int(0.75 * len(indices))
        train.extend(indices[:cutoff])
        test.extend(indices[cutoff:])
    groups = [record for _, record in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    grouped = next(splitter.split(rows, groups=groups))
    return {'segment': (train, test), 'record': grouped}


def shared_records(rows, train, test):
    return {rows[i][1] for i in train} & {rows[i][1] for i in test}


if __name__ == '__main__':
    # Synthetic identifiers repeat across segments. Ordering affects the first split.
    rows = [(label, f'{label}-{i % 6}')
            for label in ('SR', 'AFib', 'PACE', 'AT') for i in range(30)]
    for strategy, (train, test) in compare_splits(rows).items():
        overlap = shared_records(rows, train, test)
        print(f'{strategy}: train={len(train)}, test={len(test)}, '
              f'shared records={len(overlap)}')
    print('Record separation alone does not establish patient separation.')
