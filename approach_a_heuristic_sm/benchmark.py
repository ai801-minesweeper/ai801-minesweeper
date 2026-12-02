"""Run the SM and SF heuristic solvers on paired beginner boards."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

from approach_a_heuristic import logic_solver, probability_solver
from env.minesweeper_env import MinesweeperEnv

from .solver import choose_move


def _choose_sf_move(env, observation, known_mines, rng):
    """Use the team's SF benchmark policy with the shared reveal-only environment."""
    clues = env.to_logic_input(observation)
    mask = env.get_action_mask()
    safe, mines = logic_solver.solve(clues)
    known_mines.update(mines)

    for cell in safe:
        if mask[cell] and cell not in known_mines:
            return cell, "deduction"

    risks = {
        cell: risk
        for cell, risk in probability_solver.estimate_mine_probabilities(clues).items()
        if mask[cell] and cell not in known_mines
    }
    if risks:
        cell = min(risks, key=risks.get)
        return cell, "probability" if risks[cell] else "deduction"

    legal = [(int(row), int(col)) for row, col in zip(*mask.nonzero())]
    candidates = [cell for cell in legal if cell not in known_mines]
    return rng.choice(candidates or legal), "probability"


def run_trial(solver, seed):
    """Run one policy on a seeded beginner board and return its metrics."""
    if solver not in ("SF", "SM"):
        raise ValueError(f"unknown benchmark solver: {solver}")
    env = MinesweeperEnv(preset="beginner", seed=seed)
    observation = env.reset()
    rng = Random(seed)
    known_mines = set()
    methods = Counter()
    started = perf_counter()

    for turn in range(env.rows * env.cols):
        if turn == 0:
            action, method = (env.rows // 2, env.cols // 2), "opening"
        elif solver == "SF":
            action, method = _choose_sf_move(env, observation, known_mines, rng)
        else:
            action, method = choose_move(env, observation)

        if not env.get_action_mask()[action]:
            raise RuntimeError(f"{solver} chose illegal action {action} on seed {seed}")
        methods[method] += 1
        observation, _, done, info = env.step(action)
        if done:
            return {
                "solver": solver,
                "seed": seed,
                "outcome": info["outcome"],
                "moves": turn + 1,
                "guesses": methods["probability"] + methods["fallback"],
                "fallbacks": methods["fallback"],
                "runtime_ms": (perf_counter() - started) * 1000,
            }

    raise RuntimeError(f"{solver} did not finish seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=500, help="boards per solver (default: 500)")
    parser.add_argument("--start-seed", type=int, default=10001, help="first board seed (default: 10001)")
    parser.add_argument("--csv", type=Path, help="optional new file for per-game metrics")
    args = parser.parse_args()
    if args.trials < 1 or args.start_seed < 0:
        parser.error("trials must be positive and start-seed must be nonnegative")
    if args.csv and args.csv.exists():
        parser.error(f"CSV already exists: {args.csv}")

    seeds = range(args.start_seed, args.start_seed + args.trials)
    records = []
    print(f"Beginner boards, seeds {seeds.start}–{seeds.stop - 1}, center opening")
    for solver in ("SF", "SM"):
        trials = [run_trial(solver, seed) for seed in seeds]
        records.extend(trials)
        wins = sum(trial["outcome"] == "win" for trial in trials)
        guesses = sum(trial["guesses"] for trial in trials)
        fallbacks = sum(trial["fallbacks"] for trial in trials)
        avg_ms = sum(trial["runtime_ms"] for trial in trials) / args.trials
        print(
            f"{solver}: {wins}/{args.trials} wins ({wins / args.trials:.1%}), "
            f"{guesses} guesses ({guesses / args.trials:.3f}/game), "
            f"{fallbacks} fallbacks, {avg_ms:.2f} ms/game"
        )

    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
