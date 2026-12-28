# TASK 3
import keras
from sklearn.model_selection import train_test_split

seed = 7  # Teamnr.


def cifar_load(seed):
    (X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

    X_train, X_test = X_train.astype("float32") / 255, X_test.astype("float32") / 255

    # validation set comes from the training part, the test part stays untouched until task 8
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=10_000, stratify=y_train, random_state=seed
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
