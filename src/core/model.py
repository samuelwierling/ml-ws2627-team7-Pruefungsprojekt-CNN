import csv
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import keras
from keras.src.trainers.trainer import BaseTrainer

seq = keras.models.Sequential

HISTORY_DIR = Path("./out/model_history")
MODEL_DIR = Path("./out/models")


def build_cnn(filter_factor: float = 1) -> BaseTrainer:
    def filters(base: int) -> int:
        return int(base * filter_factor)

    return seq(
        [
            keras.Input(shape=(32, 32, 3)),
            keras.layers.Conv2D(filters(32), (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(filters(64), (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(filters(64), (3, 3), activation="relu"),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )


@dataclass(slots=True)
class Model:
    name: str
    # BaseTrainer rather than Sequential: pyright can't resolve Sequential's backend-dependent bases
    # a function (called with filter_factor), so every run gets a new network built after the seed is set
    build: Callable[[float], BaseTrainer] = build_cnn
    filter_factor: float = 1
    learning_rate: float = 0.001
    # added to the team seed for the network and shuffling, the data split stays the same
    seed_offset: int = 0
    epochs: int = 25
    batch_size: int = 64
    # epochs without a new lowest val_loss before stopping, None = no early stopping
    patience: int | None = 3

    @property
    def history_path(self) -> Path:
        return HISTORY_DIR / f"{self.name}.csv"

    @property
    def model_path(self) -> Path:
        return MODEL_DIR / f"{self.name}.keras"


# models
models = {
    spec.name: spec
    for spec in [
        Model("cnn_01"),
    ]
}

# task 6: every run lasts equally long and differs from tuning_base in one value only
tuning_base = Model("t6_base", epochs=15, patience=None)
tuning_spread = [
    tuning_base,
    replace(tuning_base, name="t6_base_seed100", seed_offset=100),
    replace(tuning_base, name="t6_base_seed200", seed_offset=200),
]
tuning_learning_rates = [
    replace(tuning_base, name=f"t6_lr_{rate}", learning_rate=rate)
    for rate in (0.0003, 0.003)
]
tuning_filter_factors = [
    replace(tuning_base, name=f"t6_filters_{factor}", filter_factor=factor)
    for factor in (0.5, 2)
]
tuning_models = [*tuning_spread, *tuning_learning_rates, *tuning_filter_factors]


class EpochTimeCallback(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        duration = time.perf_counter() - self.start_time
        self.epoch_times.append(duration)


def write_history(path: Path, history: dict[str, list[float]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", *history])
        for epoch, values in enumerate(zip(*history.values(), strict=True), start=1):
            writer.writerow([epoch, *values])


def create_cnn(_seed, _data_bundle, _model: Model):
    # the test set stays untouched until task 8
    (X_train, y_train), (X_val, y_val), _ = _data_bundle

    keras.utils.set_random_seed(_seed + _model.seed_offset)
    cnn = _model.build(_model.filter_factor)

    cnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=_model.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("------- ", _model.name, " -------")
    weights = cast(seq, cnn).trainable_weights
    print("Trainable parameters:", sum(math.prod(w.shape) for w in weights))

    time_callback = EpochTimeCallback()
    callbacks: list[keras.callbacks.Callback] = [time_callback]
    if _model.patience is not None:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=_model.patience,
                restore_best_weights=True,
            )
        )

    fit_result = cnn.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=_model.epochs,
        callbacks=callbacks,
        batch_size=_model.batch_size,
    )

    history = {**fit_result.history, "duration_s": time_callback.epoch_times}
    write_history(_model.history_path, history)

    _model.model_path.parent.mkdir(parents=True, exist_ok=True)
    keras.saving.save_model(cnn, _model.model_path)

    val_loss = history["val_loss"]
    best = val_loss.index(min(val_loss))
    print(
        f"\nBest epoch: {best + 1} of {len(val_loss)}"
        f" (val_loss {val_loss[best]:.4f}, val_accuracy {history['val_accuracy'][best]:.4f})"
    )

    return cnn, history
