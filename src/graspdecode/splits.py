"""Outer evaluation splits; indices are positional."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(df: pd.DataFrame, split: str, seed: int = 0):
    """Yield (test person, train indices, test indices)."""
    p, s = df.person.to_numpy(), df.series.to_numpy()
    if split == 'random':
        train, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=seed, stratify=df.label)
        yield 0, train, test  # 0 denotes a pooled test set
        return
    for person in sorted(np.unique(p)):
        if split == 'loso':
            train, test = np.flatnonzero(p != person), np.flatnonzero(p == person)
        elif split == 'within':
            train = np.flatnonzero((p == person) & (s <= 6))
            test = np.flatnonzero((p == person) & (s >= 7))
        else:
            raise ValueError(split)
        if not len(train) or not len(test):
            raise ValueError(f'Empty split for person {person}')
        yield int(person), train, test
