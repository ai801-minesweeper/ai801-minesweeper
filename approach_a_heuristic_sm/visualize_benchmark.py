"""Plot win rates and guesses from paired Approach A benchmark CSVs."""

import argparse
import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


SOLVERS = {
    "SF": ("Existing solver", "#2E7D32"),
    "SM": ("With board-wide mine count", "#008577"),
}


def _read_trials(path):
    trials = {solver: {} for solver in SOLVERS}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"solver", "seed", "outcome", "guesses"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} is missing benchmark columns")
        for row in reader:
            solver = row["solver"]
            outcome = row["outcome"]
            try:
                seed, guesses = int(row["seed"]), int(row["guesses"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid seed or guess count on line {reader.line_num} of {path}") from error
            if solver not in trials or outcome not in {"win", "loss"} or guesses < 0:
                raise ValueError(f"invalid trial on line {reader.line_num} of {path}")
            if seed in trials[solver]:
                raise ValueError(f"duplicate seed {seed} for {solver} in {path}")
            trials[solver][seed] = (outcome, guesses)

    if not trials["SF"] or trials["SF"].keys() != trials["SM"].keys():
        raise ValueError(f"{path} must contain the same nonempty set of seeds for both solvers")
    return trials


def _plot_comparison(trial_sets, output):
    figure = Figure(figsize=(max(10, len(trial_sets) * 2.6), 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    win_ax, guess_ax = figure.subplots(1, 2)
    positions = range(len(trial_sets))
    labels = [f"Set {i + 1}\n{len(trials['SF']):,} boards" for i, trials in enumerate(trial_sets)]
    width = 0.34
    max_guesses = 0

    for index, (solver, (label, color)) in enumerate(SOLVERS.items()):
        rate, guesses = [], []
        for trials in trial_sets:
            results = trials[solver].values()
            rate.append(100 * sum(outcome == "win" for outcome, _ in results) / len(results))
            guesses.append(sum(count for _, count in results))
        max_guesses = max(max_guesses, *guesses)
        centers = [position + (index - 0.5) * width for position in positions]
        win_bars = win_ax.bar(
            centers, rate, width, color=color, edgecolor="#333333", linewidth=0.6, label=label
        )
        guess_bars = guess_ax.bar(centers, guesses, width, color=color, edgecolor="#333333", linewidth=0.6)
        win_ax.bar_label(win_bars, fmt="%.1f%%", padding=4)
        guess_ax.bar_label(guess_bars, fmt="%d", padding=4)

    figure.suptitle("Approach A on Beginner Boards", fontsize=14)
    win_ax.set(title="Win Rate", ylabel="Win rate (%)", ylim=(0, 110))
    win_ax.set_yticks(range(0, 101, 20))
    guess_ax.set(
        title="Total Guesses", ylabel="Guesses excluding openings", ylim=(0, max(5, max_guesses * 1.16))
    )
    guess_ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for axis in (win_ax, guess_ax):
        axis.set_xticks(positions, labels)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#D0D0D0", linestyle="--", alpha=0.7)
    figure.legend(loc="outside lower center", ncol=2, fontsize=10, frameon=False)
    figure.savefig(output, dpi=300, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+", help="benchmark CSVs in the order to display")
    parser.add_argument("--output", type=Path, default=Path("approach_a_paired_results.png"), help="output PNG path")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("output must be a new .png file")
    try:
        trial_sets = [_read_trials(path) for path in args.csv]
        _plot_comparison(trial_sets, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
