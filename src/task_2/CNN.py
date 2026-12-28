import csv
import os
import keras
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time

SEED = 7  # Teamnr.


def write_one_example_per_digit(X_train, y_train):
    figure, axes = plt.subplots(2, 5, figsize=(10, 4))

    for digit, axis in zip(range(10), axes.flat):
        example = X_train[y_train == digit][0]
        axis.imshow(example, cmap="gray")
        axis.set_title(str(digit))
        axis.axis("off")

    figure.tight_layout()
    os.makedirs("./out", exist_ok=True)
    figure.savefig("./out/one_example_per_digit.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


class EpochTimeCallback(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        duration = time.perf_counter() - self.start_time
        self.epoch_times.append(duration)


# Callback initialisieren und in fit übergeben
time_callback = EpochTimeCallback()
time_callback.epoch_times = []


def MNIST(SEED):
    keras.utils.set_random_seed(SEED)

    # load data
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    write_one_example_per_digit(X_train, y_train)

    # normalize data
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # additional dimension for Conv2D:
    X_train = X_train[..., None]
    X_test = X_test[..., None]

    # split validation data from the training examples -> validation is used during training != test data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=10000, stratify=y_train, random_state=SEED
    )

    CNN = keras.models.Sequential(
        [
            keras.Input(shape=(28, 28, 1)),
            keras.layers.Conv2D(32, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )

    CNN.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    history = CNN.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        callbacks=[time_callback],
        batch_size=64,
    )

    test_loss, test_accuracy = CNN.evaluate(X_test, y_test)

    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print("\nHistory keys:", history.history.keys())
    print("Epoch durations:", time_callback.epoch_times)

    # Nach CNN.fit ausführen

    with open(
        "./out/task_2_history.csv", "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["Epoche", "Trainings-Accuracy", "Validierungs-Accuracy", "Dauer (s)"]
        )

        for epoch in range(len(history.history["accuracy"])):
            writer.writerow(
                [
                    epoch + 1,
                    f"{history.history['accuracy'][epoch]:.4f}",
                    f"{history.history['val_accuracy'][epoch]:.4f}",
                    f"{time_callback.epoch_times[epoch]:.4f}",
                ]
            )


# if __name__ == "__main__":
#     MNIST()
