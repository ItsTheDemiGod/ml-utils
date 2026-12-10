"""Stratified splitting helpers.

sklearn's train_test_split is two-way only; split_three does a
stratified three-way split in a single call.
"""

from collections import defaultdict
import random


def split_three(labels, ratios=(0.7, 0.15, 0.15), seed=0):
    """Return (train_idx, val_idx, test_idx), stratified by label.

    Each class is shuffled independently and then cut at the given
    ratios, so every split keeps roughly the original class balance.
    """
    if len(ratios) != 3:
        raise ValueError("ratios must have exactly three values")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1.0")

    rng = random.Random(seed)
    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)

    train, val, test = [], [], []
    for label in sorted(by_class, key=str):
        indices = by_class[label]
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        train.extend(indices[:n_train])
        val.extend(indices[n_train:n_train + n_val])
        test.extend(indices[n_train + n_val:])

    for part in (train, val, test):
        rng.shuffle(part)
    return train, val, test


def class_balance(labels, indices):
    """Fraction of each class within the given subset of indices."""
    counts = defaultdict(int)
    for i in indices:
        counts[labels[i]] += 1
    total = len(indices) or 1
    return {label: count / total for label, count in counts.items()}
