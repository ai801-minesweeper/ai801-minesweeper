"""
Visualization Script for Approach A (Heuristic Logic + CSP Probability Solver)
Generates two clean figures for the course report without modifying Shawn's solver files:
  1. approach_a_heuristic/board_and_prob_heatmap.png  (Minesweeper board + Approach A mine-probability heatmap)
  2. approach_a_heuristic/side_by_side_a_vs_b.png     (Same board evaluated by Approach A vs. Approach B DQN)
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from env.minesweeper_env import MinesweeperEnv
from approach_a_heuristic import logic_solver, probability_solver
from approach_b_dqn.agent import DoubleDQNAgent


def get_approach_a_analysis(env: MinesweeperEnv, obs: np.ndarray):
    """Runs Shawn's logic_solver and probability_solver on the current board."""
    logic_input = env.to_logic_input(obs)
    mask = env.get_action_mask()

    safe_cells, mine_cells = logic_solver.solve(logic_input)
    probs = probability_solver.estimate_mine_probabilities(logic_input)

    # Build a 9x9 grid of mine probabilities for frontier/deduced cells
    prob_grid = np.full((env.rows, env.cols), np.nan)
    for (r, c), p in probs.items():
        if mask[r, c]:
            prob_grid[r, c] = p

    # Overlay deterministic deductions (0.0 = proven safe, 1.0 = proven mine)
    for (r, c) in safe_cells:
        if mask[r, c]:
            prob_grid[r, c] = 0.0
    for (r, c) in mine_cells:
        if mask[r, c]:
            prob_grid[r, c] = 1.0

    # Choose next move using Approach A's exact hierarchy
    det_move = logic_solver.get_next_deterministic_move(logic_input)
    if det_move is not None:
        chosen_move = det_move
        mode = "Deterministic Safe"
    else:
        chosen_move = probability_solver.get_best_guess(logic_input, mask)
        mode = "CSP Best Guess"

    return prob_grid, chosen_move, mode


def sample_midgame_board(env: MinesweeperEnv):
    """Steps 3 moves into a game using Approach A to reach an informative frontier."""
    while True:
        obs = env.reset()
        done = False
        for step in range(3):
            if step == 0:
                r, c = env.rows // 2, env.cols // 2
            else:
                _, (r, c), _ = get_approach_a_analysis(env, obs)
            obs, _, done, _ = env.step((r, c))
            if done:
                break
        if not done and np.sum(obs == -1) >= 15:
            return obs


def draw_board_panel(ax, obs: np.ndarray, next_rc, title: str):
    rows, cols = obs.shape
    board_bg = np.where(obs >= 0, 0.92, 0.72)
    ax.imshow(board_bg, cmap="gray", vmin=0, vmax=1)
    for r in range(rows):
        for c in range(cols):
            cell = obs[r, c]
            label = "?" if cell < 0 else ("" if cell == 0 else str(cell))
            if (r, c) == next_rc:
                label = "[X]"
                color = "red"
            else:
                color = "black" if cell > 0 else "dimgray"
            ax.text(c, r, label, ha="center", va="center", fontsize=10, fontweight="bold", color=color)

    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))


def plot_approach_a_heatmap():
    env = MinesweeperEnv(preset="beginner")
    obs = sample_midgame_board(env)
    prob_grid, (best_r, best_c), mode = get_approach_a_analysis(env, obs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    draw_board_panel(
        ax1,
        obs,
        (best_r, best_c),
        f"Minesweeper Board ({mode}: [X] at ({best_r}, {best_c}))"
    )

    # Reversed RdYlGn ('RdYlGn_r') so 0.0 mine risk = Green (Safe) and 1.0 = Red (Mine)
    heatmap = ax2.imshow(prob_grid, cmap="RdYlGn_r", vmin=0.0, vmax=1.0)
    for r in range(env.rows):
        for c in range(env.cols):
            if not np.isnan(prob_grid[r, c]):
                ax2.text(c, r, f"{prob_grid[r, c]:.2f}", ha="center", va="center", fontsize=8)

    plt.colorbar(heatmap, ax=ax2, fraction=0.046, pad=0.04, label="Mine Probability P(mine)")
    ax2.set_title("Approach A Frontier Risk (Green = 0% Mine, Red = 100% Mine)", fontsize=11)
    ax2.set_xticks(range(env.cols))
    ax2.set_yticks(range(env.rows))

    plt.tight_layout()
    out_path = "approach_a_heuristic/board_and_prob_heatmap.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")
    return env, obs, prob_grid, (best_r, best_c), mode


def plot_side_by_side_comparison(env, obs, prob_grid, move_a, mode_a, model_path="approach_b_dqn/beginner_model.pt"):
    if not os.path.exists(model_path):
        print(f"Skipping A vs B comparison ({model_path} not found).")
        return

    agent = DoubleDQNAgent(rows=env.rows, cols=env.cols, use_onehot=True)
    agent.policy_net.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.policy_net.eval()

    state_tensor = torch.from_numpy(env.to_cnn_input(obs)).float().unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_values = agent.policy_net(state_tensor).cpu().numpy().reshape(env.rows, env.cols)

    mask = env.get_action_mask()
    masked_q = np.where(mask, q_values, np.nan)
    move_b = np.unravel_index(np.nanargmax(masked_q), (env.rows, env.cols))
    move_b = (int(move_b[0]), int(move_b[1]))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))

    draw_board_panel(ax1, obs, move_a, f"Board State (A-> {move_a} | B-> {move_b})")

    im_a = ax2.imshow(prob_grid, cmap="RdYlGn_r", vmin=0.0, vmax=1.0)
    for r in range(env.rows):
        for c in range(env.cols):
            if not np.isnan(prob_grid[r, c]):
                ax2.text(c, r, f"{prob_grid[r, c]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im_a, ax=ax2, fraction=0.046, pad=0.04, label="P(mine)")
    ax2.set_title(f"Approach A: CSP Mine Risk ({mode_a})", fontsize=11)
    ax2.set_xticks(range(env.cols))
    ax2.set_yticks(range(env.rows))

    im_b = ax3.imshow(masked_q, cmap="RdYlGn")
    for r in range(env.rows):
        for c in range(env.cols):
            if not np.isnan(masked_q[r, c]):
                ax3.text(c, r, f"{masked_q[r, c]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im_b, ax=ax3, fraction=0.046, pad=0.04, label="Predicted Q-Value")
    ax3.set_title(f"Approach B: Double DQN Q-Values (Choice {move_b})", fontsize=11)
    ax3.set_xticks(range(env.cols))
    ax3.set_yticks(range(env.rows))

    plt.tight_layout()
    out_path = "approach_a_heuristic/side_by_side_a_vs_b.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    env_inst, obs_snap, p_grid, a_rc, a_mode = plot_approach_a_heatmap()
    plot_side_by_side_comparison(env_inst, obs_snap, p_grid, a_rc, a_mode)
