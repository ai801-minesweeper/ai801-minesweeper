# Benchmarking Heuristic and Reinforcement Learning Approaches in Minesweeper

AI 801 · Foundations of Artificial Intelligence · Fall 2026

How well can an agent learn to play Minesweeper from rewards, and how does it compare with a solver that starts with the rules? We evaluated a logic and constraint solver and two Double DQN agents in a shared Python simulator. We also tested whether giving the logic solver the board’s remaining mine count helps it make better guesses.

## Approaches

- **Shared simulator.** Places mines outside the first clicked cell and its neighbors, reveals connected empty areas, and provides an action mask for legal clicks.
- **Approach A · Logic and constraint solving.** Uses single-clue rules and subset-difference deduction to find safe cells and mines. When deduction stalls, it estimates mine risk by counting layouts within groups of connected clues.
- **Approach A extension · Board-wide mine count.** Builds on the same deduction rules. It counts layouts consistent with both the visible clues and the remaining mine total, then compares the risk of unopened cells across the board.
- **Approach B · Double DQN.** Two convolutional agents learn to choose clicks from experience and rewards. The configurations differ in reward shaping, input representation, and discounting.

## Results

### Original team benchmark

| Agent | Board | Games | Win rate | Mean time per game |
| --- | --- | ---: | ---: | ---: |
| Random legal clicks | Beginner (9 × 9) | 500 | 0.0% | 0.28 ms |
| Double DQN v1 | Beginner (9 × 9) | 500 | 74.2% | 11.04 ms |
| Double DQN v2 | Beginner (9 × 9) | 500 | 67.6% | 12.88 ms |
| Logic and constraint solver | Beginner (9 × 9) | 500 | 91.4% | 13.40 ms |
| Logic and constraint solver | Intermediate (16 × 16) | 200 | 83.5% | 830.31 ms |
| Logic and constraint solver | Expert (16 × 30) | 100 | 35.0% | 11.72 s |

The original runner seeds Python and NumPy’s global generator. The simulator uses its own generator, so agents can play different mine layouts even when the trial logs show the same seed. Timing depends on the machine.

[Benchmark summary](evaluation/summary_benchmarks.csv) · [Per-game logs](evaluation/trial_logs.csv) · [Comparison chart](evaluation/benchmark_comparison.png)

### Matched Approach A follow-up

Both solver versions played the same two sets of beginner boards, with a center opening on each board. Guesses exclude the opening move.

| Board seeds | Existing solver | With board-wide mine count | Guesses, existing → extension |
| --- | ---: | ---: | ---: |
| 10001–10500 | 470/500 (94.0%) | 481/500 (96.2%) | 87 → 56 |
| 20501–21000 | 461/500 (92.2%) | 489/500 (97.8%) | 93 → 47 |
| **All 1,000 boards** | **931/1,000 (93.1%)** | **970/1,000 (97.0%)** | **180 → 103** |

The follow-up passes each seed directly to the simulator and reruns the existing solver as its baseline. It compares the two complete solver versions, including how they break ties. The board-wide extension was evaluated on beginner boards.

## Run the project

From the repository root, use Python 3.10 or newer and install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Run a quick comparison and the extension’s regression tests.

```sh
python -m approach_a_heuristic_sm.benchmark --trials 10
python -m unittest approach_a_heuristic_sm.test_solver
```

Reproduce the matched follow-up and generate its figure. Use new output filenames for each run.

```sh
python -m approach_a_heuristic_sm.benchmark --csv sm_paired_trials.csv
python -m approach_a_heuristic_sm.benchmark --start-seed 20501 --csv sm_paired_holdout.csv
python -m approach_a_heuristic_sm.visualize_benchmark \
  sm_paired_trials.csv sm_paired_holdout.csv --output approach_a_paired_results.png
```

The original team benchmark uses the included Double DQN checkpoints. It rewrites the benchmark CSVs and comparison chart in `evaluation/`.

```sh
python -m evaluation.generate_benchmark_logs
```

## Repository guide

| Path | Contents |
| --- | --- |
| [`env/`](env/) | Shared simulator and board representation |
| [`approach_a_heuristic/`](approach_a_heuristic/) | Original logic and constraint solver, plus [a same-board comparison with Double DQN](approach_a_heuristic/side_by_side_a_vs_b.png) |
| [`approach_a_heuristic_sm/`](approach_a_heuristic_sm/) | Board-wide mine-count extension, tests, matched benchmark, and plotting script |
| [`approach_b2_double_dqn/`](approach_b2_double_dqn/) | Double DQN v1 training code and checkpoint |
| [`approach_b_dqn/`](approach_b_dqn/) | Double DQN v2 training code, checkpoint, logs, and [training curves](approach_b_dqn/training_curves.png) |
| [`evaluation/`](evaluation/) | Original team benchmark runner, results, and charts |

## Team

- **Shrushti Mardikar** · Board-wide mine-count extension, matched evaluation, and visualization
- **Shawn Fisher** · Shared simulator, original Approach A solver, and Double DQN v1
- **Guillermo Valencia Cantu** · Double DQN v2, team benchmark results, and visualizations

Project contact is [Guillermo Valencia Cantu](mailto:gzv5071@psu.edu).
