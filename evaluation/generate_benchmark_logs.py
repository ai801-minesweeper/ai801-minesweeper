"""
Standalone Benchmark & CSV Log Generator for AI 801 Minesweeper Project
Leaves all existing solver and agent files untouched.

Run from the ai801-minesweeper root directory:
    python -m evaluation.generate_benchmark_logs

Outputs (saved in evaluation/):
  1. summary_benchmarks.csv    - Win rates, move depths, logic vs. guess rates, and runtimes
  2. trial_logs.csv            - Game-by-game log across presets for statistical / Bayesian A/B analysis
  3. benchmark_comparison.png  - Publication-ready comparison bar charts for the final report
"""

import argparse
import csv
import inspect
import math
import os
import random
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.minesweeper_env import MinesweeperEnv
from approach_a_heuristic import logic_solver, probability_solver
from approach_b_dqn.agent import DoubleDQNAgent as OptimizedDDQNAgent


def set_trial_seed(seed: int, env: MinesweeperEnv):
    """Seeds Python, NumPy, and MinesweeperEnv (if supported) for paired board comparisons."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        sig = inspect.signature(env.reset)
        if "seed" in sig.parameters:
            return env.reset(seed=seed)
    except Exception:
        pass
    return env.reset()


def load_b2_baseline_model(rows: int = 9, cols: int = 9, ckpt_path: str = "approach_b2_double_dqn/beginner_model_double_dqn.pt"):
    """
    Dynamically inspects and loads Shawn's approach_b2_double_dqn checkpoint
    without modifying any files in approach_b2_double_dqn/.
    """
    if not os.path.exists(ckpt_path):
        print(f"[Info] {ckpt_path} not found; skipping Approach B1 (initial tuned DDQN) benchmark.")
        return None

    try:
        import approach_b2_double_dqn.model as b2_model_mod
        import approach_b2_double_dqn.agent as b2_agent_mod
    except Exception as e:
        print(f"[Warning] Could not import approach_b2_double_dqn: {e}")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(raw_ckpt, dict) and "policy_net" in raw_ckpt:
        state_dict = raw_ckpt["policy_net"]
    elif isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["model_state_dict"]
    else:
        state_dict = raw_ckpt

    # Try instantiating the agent class from approach_b2_double_dqn.agent first
    for _, cls in inspect.getmembers(b2_agent_mod, inspect.isclass):
        if cls.__module__ == b2_agent_mod.__name__ and hasattr(cls, "select_action"):
            try:
                sig = inspect.signature(cls.__init__)
                kwargs = {}
                if "rows" in sig.parameters:
                    kwargs["rows"] = rows
                if "cols" in sig.parameters:
                    kwargs["cols"] = cols
                agent_inst = cls(**kwargs)
                for net_attr in ("policy_net", "q_net", "online_net", "model", "net"):
                    if hasattr(agent_inst, net_attr):
                        net_obj = getattr(agent_inst, net_attr)
                        net_obj.load_state_dict(state_dict)
                        net_obj.eval()
                        return ("agent", agent_inst, device)
            except Exception:
                pass

    # Fallback: instantiate the nn.Module directly from approach_b2_double_dqn.model
    first_weight = next(iter(state_dict.values()))
    in_ch = int(first_weight.shape[1]) if first_weight.ndim == 4 else 3
    hidden_ch = int(first_weight.shape[0]) if first_weight.ndim == 4 else 64

    for _, cls in inspect.getmembers(b2_model_mod, inspect.isclass):
        if issubclass(cls, torch.nn.Module) and cls is not torch.nn.Module:
            try:
                sig = inspect.signature(cls.__init__)
                kwargs = {}
                if "rows" in sig.parameters:
                    kwargs["rows"] = rows
                if "cols" in sig.parameters:
                    kwargs["cols"] = cols
                if "in_channels" in sig.parameters:
                    kwargs["in_channels"] = in_ch
                if "use_onehot" in sig.parameters:
                    kwargs["use_onehot"] = (in_ch == 10)
                if "hidden_channels" in sig.parameters:
                    kwargs["hidden_channels"] = hidden_ch
                net = cls(**kwargs).to(device)
                net.load_state_dict(state_dict)
                net.eval()
                return ("net", net, device)
            except Exception:
                pass

    print(f"[Warning] Could not match architecture for {ckpt_path}; skipping.")
    return None


def select_b2_action(b2_loaded, env: MinesweeperEnv, obs: np.ndarray):
    kind, obj, device = b2_loaded
    cnn_in = env.to_cnn_input(obs)
    mask = env.get_action_mask()

    if kind == "agent":
        sig = inspect.signature(obj.select_action)
        if len(sig.parameters) >= 3:
            act = obj.select_action(cnn_in, mask, 0.0)
        else:
            act = obj.select_action(cnn_in, mask)
        if isinstance(act, (int, np.integer)):
            return (int(act) // env.cols, int(act) % env.cols)
        return (int(act[0]), int(act[1]))

    state_t = torch.from_numpy(cnn_in).float().unsqueeze(0).to(device)
    with torch.no_grad():
        q_vals = obj(state_t).detach().cpu().numpy().reshape(env.rows, env.cols)
    masked_q = np.where(mask, q_vals, -1e9)
    idx = int(np.argmax(masked_q))
    return (idx // env.cols, idx % env.cols)


def apply_known_flags_if_supported(env: MinesweeperEnv, obs: np.ndarray, mine_cells: set):
    """If MinesweeperEnv exposes a flag method, flags proven mines so constraints stay tight."""
    if not mine_cells:
        return
    for method_name in ("flag", "toggle_flag", "set_flag"):
        if hasattr(env, method_name):
            fn = getattr(env, method_name)
            for (mr, mc) in mine_cells:
                if obs[mr, mc] == -1:
                    try:
                        fn((mr, mc))
                    except TypeError:
                        try:
                            fn(mr, mc)
                        except Exception:
                            break
            return


def run_agent_trials(agent_name: str, preset: str, num_trials: int, policy_fn, progress_every: int = 50):
    env = MinesweeperEnv(preset=preset)
    records = []
    t_start_all = time.perf_counter()

    for trial in range(1, num_trials + 1):
        seed = 10000 + trial
        obs = set_trial_seed(seed, env)
        done = False
        moves = 0
        det_moves = 0
        guess_moves = 0
        known_mines = set()
        t0 = time.perf_counter()

        while not done:
            if moves == 0:
                r, c = env.rows // 2, env.cols // 2
                move_type = "opening"
            else:
                r, c, move_type = policy_fn(env, obs, known_mines)

            if move_type == "det":
                det_moves += 1
            elif move_type == "guess":
                guess_moves += 1

            obs, _, done, info = env.step((r, c))
            moves += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        outcome = info.get("outcome", "loss")
        won = 1 if outcome == "win" else 0

        records.append({
            "agent": agent_name,
            "preset": preset,
            "trial": trial,
            "seed": seed,
            "outcome": outcome,
            "won": won,
            "moves": moves,
            "deterministic_moves": det_moves,
            "guess_moves": guess_moves,
            "runtime_ms": round(elapsed_ms, 3),
        })

        if trial % progress_every == 0 or trial == num_trials:
            wins_so_far = sum(r["won"] for r in records)
            wr = (wins_so_far / trial) * 100.0
            elapsed_total = time.perf_counter() - t_start_all
            print(f"  [{agent_name:<26} | {preset:<12}] {trial:4d}/{num_trials} | Win Rate: {wr:5.1f}% | Elapsed: {elapsed_total:5.1f}s")

    return records


def summarize_records(records: list) -> dict:
    n = len(records)
    wins = sum(r["won"] for r in records)
    p = wins / n if n > 0 else 0.0
    se = math.sqrt(p * (1.0 - p) / n) if n > 0 else 0.0
    ci95 = 1.96 * se * 100.0

    moves_all = [r["moves"] for r in records]
    moves_loss = [r["moves"] for r in records if r["won"] == 0]
    runtimes_ms = [r["runtime_ms"] for r in records]
    total_post_open = sum(r["deterministic_moves"] + r["guess_moves"] for r in records)
    total_det = sum(r["deterministic_moves"] for r in records)
    total_moves = sum(moves_all)
    total_time_ms = sum(runtimes_ms)

    return {
        "agent": records[0]["agent"],
        "preset": records[0]["preset"],
        "trials": n,
        "wins": wins,
        "win_rate_pct": round(p * 100.0, 2),
        "ci95_pct": round(ci95, 2),
        "avg_moves": round(float(np.mean(moves_all)), 2),
        "avg_loss_survival_moves": round(float(np.mean(moves_loss)), 2) if moves_loss else 0.0,
        "deterministic_move_pct": round((total_det / total_post_open) * 100.0, 2) if total_post_open > 0 else 0.0,
        "avg_game_ms": round(float(np.mean(runtimes_ms)), 3),
        "avg_move_ms": round(total_time_ms / max(1, total_moves), 4),
    }


def make_approach_a_policy():
    def policy(env: MinesweeperEnv, obs: np.ndarray, known_mines: set):
        logic_input = env.to_logic_input(obs)
        mask = env.get_action_mask()

        safe_cells, mine_cells = logic_solver.solve(logic_input)
        known_mines.update(mine_cells)
        apply_known_flags_if_supported(env, obs, known_mines)

        valid_safe = [c for c in safe_cells if mask[c[0], c[1]] and c not in known_mines]
        if valid_safe:
            return valid_safe[0][0], valid_safe[0][1], "det"

        probs = probability_solver.estimate_mine_probabilities(logic_input)
        valid_probs = {cell: p for cell, p in probs.items() if mask[cell[0], cell[1]] and cell not in known_mines}
        if valid_probs:
            best_cell = min(valid_probs, key=valid_probs.get)
            move_type = "det" if valid_probs[best_cell] == 0.0 else "guess"
            return best_cell[0], best_cell[1], move_type

        candidates = [(int(r), int(c)) for r, c in zip(*mask.nonzero()) if (int(r), int(c)) not in known_mines]
        if not candidates:
            candidates = [(int(r), int(c)) for r, c in zip(*mask.nonzero())]
        choice = random.choice(candidates)
        return choice[0], choice[1], "guess"

    return policy


def make_random_policy():
    def policy(env: MinesweeperEnv, obs: np.ndarray, known_mines: set):
        mask = env.get_action_mask()
        valid = np.flatnonzero(mask.flatten())
        idx = int(random.choice(valid))
        return int(idx // env.cols), int(idx % env.cols), "guess"
    return policy


def plot_benchmark_charts(summaries: list, out_path: str):
    beg = [s for s in summaries if s["preset"] == "beginner"]
    a_scales = [s for s in summaries if s["agent"] == "Approach_A_Heuristic_CSP"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    label_map = {
        "Random_Baseline": "Random\nBaseline",
        "Approach_B1_Initial_DDQN": "Approach B (v1)\nInitial DDQN",
        "Approach_B2_Optimized_DDQN": "Approach B (v2)\nOptimized Conv DDQN",
        "Approach_A_Heuristic_CSP": "Approach A\nHeuristic + CSP",
    }
    color_map = {
        "Random_Baseline": "#9e9e9e",
        "Approach_B1_Initial_DDQN": "#ff9800",
        "Approach_B2_Optimized_DDQN": "#1f77b4",
        "Approach_A_Heuristic_CSP": "#2ca02c",
    }

    x_labels = [label_map.get(s["agent"], s["agent"]) for s in beg]
    y_vals = [s["win_rate_pct"] for s in beg]
    y_errs = [s["ci95_pct"] for s in beg]
    bar_colors = [color_map.get(s["agent"], "#607d8b") for s in beg]

    bars1 = ax1.bar(x_labels, y_vals, yerr=y_errs, capsize=5, color=bar_colors, width=0.58)
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("Beginner (9x9) Win Rate Comparison (+/- 95% CI)", fontweight="bold")
    ax1.set_ylim(0, max(y_vals + [75]) * 1.18)
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, y_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    preset_labels = [s["preset"].title() for s in a_scales]
    a_vals = [s["win_rate_pct"] for s in a_scales]
    a_errs = [s["ci95_pct"] for s in a_scales]
    bars2 = ax2.bar(preset_labels, a_vals, yerr=a_errs, capsize=5, color=["#2ca02c", "#17becf", "#9467bd"][:len(a_scales)], width=0.52)
    ax2.set_ylabel("Win Rate (%)")
    ax2.set_title("Approach A Scaling Across Board Presets", fontweight="bold")
    ax2.set_ylim(0, max(a_vals + [75]) * 1.18)
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, a_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"Saved comparison chart to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Minesweeper benchmark CSV logs without modifying solver code.")
    parser.add_argument("--beginner-trials", type=int, default=500)
    parser.add_argument("--intermediate-trials", type=int, default=200)
    parser.add_argument("--expert-trials", type=int, default=100)
    args = parser.parse_args()

    out_dir = "evaluation"
    os.makedirs(out_dir, exist_ok=True)

    all_records = []
    summaries = []

    print("=" * 76)
    print("RUNNING PAIRED BENCHMARK TRIALS (AI 801 MINESWEEPER)")
    print("=" * 76)

    # 1. Random Legal Baseline on Beginner
    rec_rand = run_agent_trials("Random_Baseline", "beginner", args.beginner_trials, make_random_policy(), progress_every=100)
    all_records.extend(rec_rand)
    summaries.append(summarize_records(rec_rand))

    # 2. Approach B (v1) - Shawn's initial tuned Double DQN (if checkpoint exists)
    b2_loaded = load_b2_baseline_model(rows=9, cols=9)
    if b2_loaded is not None:
        def b1_policy(env, obs, _):
            r, c = select_b2_action(b2_loaded, env, obs)
            return r, c, "dqn"
        rec_b1 = run_agent_trials("Approach_B1_Initial_DDQN", "beginner", args.beginner_trials, b1_policy, progress_every=100)
        all_records.extend(rec_b1)
        summaries.append(summarize_records(rec_b1))

    # 3. Approach B (v2) - Optimized Fully-Convolutional Double DQN with Huber Loss
    opt_model_path = "approach_b_dqn/beginner_model.pt"
    if os.path.exists(opt_model_path):
        opt_agent = OptimizedDDQNAgent(rows=9, cols=9, use_onehot=True)
        opt_agent.policy_net.load_state_dict(torch.load(opt_model_path, map_location=opt_agent.device))
        opt_agent.policy_net.eval()

        def b2_opt_policy(env, obs, _):
            r, c = opt_agent.select_action(env.to_cnn_input(obs), env.get_action_mask(), epsilon=0.0)
            return r, c, "dqn"

        rec_b2 = run_agent_trials("Approach_B2_Optimized_DDQN", "beginner", args.beginner_trials, b2_opt_policy, progress_every=100)
        all_records.extend(rec_b2)
        summaries.append(summarize_records(rec_b2))

    # 4. Approach A (Heuristic Logic + CSP Probability) across Beginner, Intermediate, and Expert
    a_policy = make_approach_a_policy()
    for preset, n_trials, prog in [
        ("beginner", args.beginner_trials, 100),
        ("intermediate", args.intermediate_trials, 50),
        ("expert", args.expert_trials, 25),
    ]:
        rec_a = run_agent_trials("Approach_A_Heuristic_CSP", preset, n_trials, a_policy, progress_every=prog)
        all_records.extend(rec_a)
        summaries.append(summarize_records(rec_a))

    # Write trial-level CSV
    trial_csv = os.path.join(out_dir, "trial_logs.csv")
    with open(trial_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)

    # Write summary CSV
    summary_csv = os.path.join(out_dir, "summary_benchmarks.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    # Print formatted summary table
    print("\n" + "=" * 98)
    print(f"{'Agent':<28} | {'Preset':<12} | {'Trials':>6} | {'Win Rate (95% CI)':>19} | {'Avg Moves':>9} | {'ms/Game':>8}")
    print("-" * 98)
    for s in summaries:
        wr_str = f"{s['win_rate_pct']:5.1f}% (+/-{s['ci95_pct']:4.1f}%)"
        print(f"{s['agent']:<28} | {s['preset']:<12} | {s['trials']:>6} | {wr_str:>19} | {s['avg_moves']:>9.2f} | {s['avg_game_ms']:>8.2f}")
    print("=" * 98)
    print(f"\nSaved {trial_csv} ({len(all_records)} rows)")
    print(f"Saved {summary_csv}")

    plot_benchmark_charts(summaries, os.path.join(out_dir, "benchmark_comparison.png"))


if __name__ == "__main__":
    main()
