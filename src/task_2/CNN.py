import keras
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time

SEED = 7 # Teamnr.

def show_one_example_per_digit():
    figure, axes = plt.subplots(2, 5, figsize=(10, 4))

    for digit, axis in zip(range(10), axes.flat):
        example = X_train[y_train == digit][0]
        axis.imshow(example, cmap="gray")
        axis.set_title(str(digit))
        axis.axis("off")

    figure.suptitle("Ein Beispielbild pro Ziffer")
    figure.tight_layout()
    plt.show()


class EpochTimeCallback(keras.callbacks.Callback):

    def __init__(self):
        super().__init__()
        self.epoch_times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        duration = time.perf_counter() - self.start_time

        if epoch > 0:
            self.epoch_times.append(duration)
            print(f"Epoche {epoch + 1}: {duration:.2f} s")

if __name__ == "__main__":
    keras.utils.set_random_seed(SEED)

    # load data
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    # show_one_example_per_digit()
    
    # normalize data
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # additional dimension for Conv2D:
    X_train = X_train[...,None]
    X_test = X_test[...,None]
    
    # split validation data from the training examples -> validation is used during training != test data
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=10000,
        stratify=y_train,
        random_state=SEED
    )

    CNN = keras.models.Sequential([
        keras.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax")
    ])

    CNN.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    # where do I put the seed?
    time_callback = EpochTimeCallback()
    history = CNN.fit(X_train, y_train, validation_data=(X_val, y_val),epochs=5,callbacks=[time_callback], batch_size=64)

    test_loss, test_accuracy = CNN.evaluate(X_test,y_test)

    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print("\nHistory keys:", history.history.keys())
    print("Epoch durations:", time_callback.epoch_times)