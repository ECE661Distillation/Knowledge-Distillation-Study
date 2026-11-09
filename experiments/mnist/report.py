"""Plot saved study metrics without PyTorch or access to images/checkpoints.

Requires matplotlib in the plotting interpreter; no package is installed here.
"""
import argparse
import csv
import json
from pathlib import Path


def plot_study(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory).resolve()
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("formal_result") is not False or summary.get("official_test_evaluated") is not False:
        raise ValueError("This plotter expects a validation-only, non-formal study")
    figures = directory / "figures"
    figures.mkdir(exist_ok=False)
    label = "Preliminary, single seed" if summary["purpose"] == "pilot" else "Debug only"
    paths = []

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            path = figures / f"{name}.{extension}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)

    for stage, names in (
        ("temperature", [r["method"] for r in summary["results"] if not r["method"].startswith("missing_")]),
        ("missing_class", [r["method"] for r in summary["results"] if r["method"].startswith("missing_")]),
    ):
        if not names:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
        for name in names:
            with (directory / name / "history.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            epochs = [int(row["epoch"]) for row in rows]
            axes[0].plot(epochs, [100 * float(row["validation_accuracy"]) for row in rows], label=name)
            axes[1].plot(epochs, [float(row["validation_ce"]) for row in rows], label=name)
        axes[0].set_ylabel("Validation accuracy (%)")
        axes[1].set_ylabel("Validation cross-entropy")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        fig.suptitle(f"{stage.replace('_', ' ').title()} — {label}")
        save(fig, f"{stage}_curves")

    temperature_results = [r for r in summary["results"] if r["method"].startswith("kd_t")]
    if temperature_results:
        temperature_results.sort(key=lambda r: r["temperature"])
        fig, ax = plt.subplots(figsize=(6, 3.8))
        temperatures = [r["temperature"] for r in temperature_results]
        ax.plot(temperatures, [100 * r["best_validation_accuracy"] for r in temperature_results], "o-")
        baseline = next(r for r in summary["results"] if r["method"] == "full_ce")
        ax.axhline(100 * baseline["best_validation_accuracy"], color="gray", linestyle="--", label="Matched CE")
        ax.set(xlabel="Temperature", ylabel="Best validation accuracy (%)", xticks=temperatures,
               title=f"Temperature comparison — {label}")
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, "temperature_accuracy")

    for result in summary["results"]:
        if not result["method"].startswith("missing_"):
            continue
        metrics = json.loads((directory / result["method"] / "validation_classes.json").read_text())
        counts = [row["examples"] for row in metrics["per_class"]]
        normalized = [[100 * value / counts[i] if counts[i] else 0 for value in row]
                      for i, row in enumerate(metrics["confusion_matrix"])]
        fig, ax = plt.subplots(figsize=(6.2, 5))
        picture = ax.imshow(normalized, vmin=0, vmax=100, cmap="Blues")
        for i, row in enumerate(normalized):
            for j, value in enumerate(row):
                if value >= 1 or i == j:
                    ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if value > 50 else "black")
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
               title=f"{result['method']}, omitted digit {summary['omitted_class']}\n{label}")
        fig.colorbar(picture, ax=ax, label="Percent within true class")
        save(fig, result["method"] + "_confusion")

    (figures / "manifest.json").write_text(json.dumps({
        "source": str(directory / "summary.json"), "classification": summary["result_classification"],
        "files": [path.name for path in paths], "official_test_evaluated": False,
    }, indent=2) + "\n")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Completed study output directory")
    args = parser.parse_args()
    for path in plot_study(args.directory):
        print(path)
