import numpy as np
import keras
import time

from core.model import Model, create_cnn
from sklearn.linear_model import LogisticRegression


def random_baseline(seed, data_bundle):
    _, (_, y_val), _ = data_bundle
    guesses = np.random.default_rng(seed).integers(10, size=y_val.shape)
    return (guesses == y_val).mean()

def nn_baseline(seed, data_bundle):
    nn = Model("t4_nn", epochs=20, patience=None, build=lambda _: keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        keras.layers.Flatten(),
        keras.layers.Dense(512, activation="relu"),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ]))
    _, history = create_cnn(seed, data_bundle, nn)
    best = np.argmin(history["val_loss"])
    return history["val_accuracy"][best], sum(history["duration_s"])

def logreg_baseline(data_bundle):
    (X_train, y_train), (X_val, y_val), _ = data_bundle
    X_train, y_train = X_train[:10_000], y_train[:10_000]

    start = time.perf_counter()
    logreg = LogisticRegression(max_iter=200).fit(X_train.reshape(len(X_train), -1), y_train[:, 0])
    duration = time.perf_counter() - start

    return logreg.score(X_val.reshape(len(X_val), -1), y_val[:, 0]), duration