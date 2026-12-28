import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from core import model

RESULTS_PATH = Path("./out/task_6_results.md")
CURVES_PATH = Path("./out/task_6_curves.png")


def read_history(spec: model.Model) -> list[dict[str, float]]:
    with spec.history_path.open(newline="", encoding="utf-8") as csv_file:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(csv_file)
        ]


def best_epoch(spec: model.Model) -> dict[str, float]:
    return min(read_history(spec), key=lambda row: row["val_loss"])


def write_results(seed: int, results_path: Path = RESULTS_PATH):
    spread_accuracies = [best_epoch(s)["val_accuracy"] for s in model.tuning_spread]
    spread = max(spread_accuracies) - min(spread_accuracies)
    base_accuracy = best_epoch(model.tuning_base)["val_accuracy"]

    lines = [
        "| Lauf | Lernrate | Filter-Faktor | Startwert | Beste Epoche"
        " | Val-Loss | Val-Accuracy | Differenz zum Bezugslauf (Prozentpunkte) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for spec in model.tuning_models:
        best = best_epoch(spec)
        accuracy = best["val_accuracy"]
        lines.append(
            f"| {spec.name} | {spec.learning_rate} | {spec.filter_factor}"
            f" | {seed + spec.seed_offset} | {best['epoch']:.0f}"
            f" | {best['val_loss']:.4f} | {accuracy:.2%}"
            f" | {(accuracy - base_accuracy) * 100:+.2f} |"
        )
    lines += ["", f"Spannweite der Bezugsläufe: {spread * 100:.2f} Prozentpunkte", ""]

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def write_curves(curves_path: Path = CURVES_PATH):
    base = model.tuning_base
    panels = [
        (
            "Lernrate",
            [(s.learning_rate, s) for s in (base, *model.tuning_learning_rates)],
        ),
        (
            "Filter-Faktor",
            [(s.filter_factor, s) for s in (base, *model.tuning_filter_factors)],
        ),
        (
            "Startwert (Team +)",
            [(s.seed_offset, s) for s in model.tuning_spread],
        ),
    ]

    figure, axes = plt.subplots(
        1, len(panels), figsize=(5 * len(panels), 4), sharey=True
    )
    for axis, (title, runs) in zip(axes, panels):
        for value, spec in sorted(runs, key=lambda run: run[0]):
            rows = read_history(spec)
            best = best_epoch(spec)
            (line,) = axis.plot(
                [row["epoch"] for row in rows],
                [row["val_loss"] for row in rows],
                label=f"{value} (Bezugslauf)" if spec is base else str(value),
            )
            axis.plot(best["epoch"], best["val_loss"], "o", color=line.get_color())
        axis.set_title(title)
        axis.set_xlabel("Epoche (Punkt = beste Epoche)")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend()
    axes[0].set_ylabel("Validierungsverlust")

    figure.tight_layout()
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
