import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

CURVES_PATH = Path("./out/task_5_curves.png")


def write_curves(history_path: Path, curves_path: Path = CURVES_PATH):
    with history_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    epochs = [int(row["epoch"]) for row in rows]
    best_row = min(rows, key=lambda row: float(row["val_loss"]))
    best_epoch = int(best_row["epoch"])

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))

    for axis, metric, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        axis.plot(epochs, [float(row[metric]) for row in rows], label="Training")
        axis.plot(
            epochs, [float(row[f"val_{metric}"]) for row in rows], label="Validierung"
        )
        axis.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            label=f"Beste Epoche ({best_epoch})",
        )
        axis.set_title(title)
        axis.set_xlabel("Epoche")
        axis.set_ylabel(title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend()

    figure.tight_layout()
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
