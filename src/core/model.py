import keras
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time

# models
models = {
    "cnn_01": keras.models.Sequential(
        [
            keras.Input(shape=(32, 32, 3)),
            keras.layers.Conv2D(32, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.MaxPooling2D((2, 2)),
            keras.layers.Conv2D(64, (3, 3), activation="relu"),
            keras.layers.Flatten(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(10, activation="softmax"),
        ]
    )
}


class EpochTimeCallback(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        duration = time.perf_counter() - self.start_time
        self.epoch_times.append(duration)


def create_cnn(seed, data_bundle, cnn, cnn_name):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_bundle

    cnn.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    print("------- ", cnn_name, " -------")

    time_callback = EpochTimeCallback()
    time_callback.epoch_times = []

    history = cnn.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=25,
        callbacks=[time_callback],
        batch_size=64,
    )

    test_loss, test_accuracy = cnn.evaluate(X_test, y_test)

    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print("\nHistory keys:", history.history.keys())
    print("Epoch durations:", time_callback.epoch_times)
