import matplotlib.pyplot as plt
import os

names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def write_one_example_per_image(data_bundle):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_bundle

    figure, axes = plt.subplots(2, 5, figsize=(10, 4))

    for digit, axis in zip(range(10), axes.flat):
        example = X_train[y_train[:, 0] == digit][0]
        axis.imshow(example, cmap="gray")
        axis.set_title(str(names[digit]))
        axis.axis("off")

    figure.tight_layout()
    os.makedirs("./out", exist_ok=True)
    figure.savefig("./out/one_example_per_image.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
