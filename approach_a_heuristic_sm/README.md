# SM’s heuristic Minesweeper solver

SM’s Approach A variant uses the shared simulator and SF’s clue and subset-difference rules. When deduction stalls, it counts mine layouts that fit the visible clues and the board’s remaining mine total. This lets it compare the risk of frontier cells and cells beyond the frontier. The solver assumes any flags in the observation mark confirmed mines.

The search limit is 100,000 states per connected clue region. If it is reached, the solver returns a move based on an approximate risk estimate and labels it `fallback`.

## Run from the repository root

```sh
python -m unittest approach_a_heuristic_sm.test_solver
python -m approach_a_heuristic_sm.benchmark --csv sm_paired_trials.csv
python -m approach_a_heuristic_sm.benchmark --start-seed 20501 --csv sm_paired_holdout.csv
python -m approach_a_heuristic_sm.visualize_benchmark sm_paired_trials.csv sm_paired_holdout.csv --output approach_a_paired_results.png
```

The benchmark passes each seed to the simulator constructor and opens at the center for both policies. SF uses the existing deduction and probability code with the team benchmark’s policy for the reveal-only simulator. A guess is a reveal with positive estimated risk or a fallback move. The optional CSV records the outcome, moves, guesses, fallbacks, and elapsed time for every game. The CLI requires a new CSV path to avoid overwriting an earlier run.

The plotting command reads the trial CSVs and uses the final report’s side-by-side bar chart style. Each input CSV becomes one test set in the chart. The command checks that both solvers played the same seeds before it plots the results.

## Beginner benchmark results

| Board seeds | Solver | Wins | Guesses | Mean time per game |
| --- | --- | ---: | ---: | ---: |
| 10001–10500 | SF | 470/500 (94.0%) | 87 | 7.61 ms |
| 10001–10500 | SM | 481/500 (96.2%) | 56 | 7.01 ms |
| 20501–21000 | SF | 461/500 (92.2%) | 93 | 7.41 ms |
| 20501–21000 | SM | 489/500 (97.8%) | 47 | 7.00 ms |

SM reached the search limit zero times in these runs. Timing is from a single machine and varies by run.
