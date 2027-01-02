import numpy as np
import keras

from core.model import Model, create_cnn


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