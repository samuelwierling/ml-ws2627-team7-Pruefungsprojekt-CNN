import numpy as np


def random_baseline(seed, data_bundle):
    _, (_, y_val), _ = data_bundle
    guesses = np.random.default_rng(seed).integers(10, size=y_val.shape)
    return (guesses == y_val).mean()