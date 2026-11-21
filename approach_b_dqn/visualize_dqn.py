"""
Clean Visualization Script for Approach B (Double DQN)
Generates two figures for the course report:
  1. approach_b_dqn/board_and_heatmap.png  (Actual Minesweeper board + Q-value heatmap)
  2. approach_b_dqn/training_curves.png    (Rolling win rate and Huber loss curves)
"""

import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

from env.minesweeper_env import MinesweeperEnv
from approach_b_dqn.agent import DoubleDQNAgent


def plot_board_and_heatmap(model_path="approach_b_dqn/beginner_model.pt"):
    env = MinesweeperEnv(preset="beginner")
    agent = DoubleDQNAgent(rows=env.rows, cols=env.cols, use_onehot=True)
    agent.policy_net.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.policy_net.eval()

    # Play 3 moves into a game (restarting if an early cascade ends the game)
    while True:
        obs = env.reset()
        done = False
        for step in range(3):
            if step == 0:
                r, c = env.rows // 2, env.cols // 2
            else:
                r, c = agent.select_action(env.to_cnn_input(obs), env.get_action_mask(), epsilon=0.0)
            obs, _, done, _ = env.step((r, c))
            if done:
                break
        if not done and np.sum(obs == -1) >= 15:
            break

    # Get the DQN's predicted Q-values for the current board
    state_tensor = torch.from_numpy(env.to_cnn_input(obs)).float().unsqueeze(0).to(agent.device)
    with torch.no_grad():
        q_values = agent.policy_net(state_tensor).cpu().numpy().reshape(env.rows, env.cols)

    # Mask out already-opened cells with NaN so only unopened squares are colored
    mask = env.get_action_mask()
    masked_q = np.where(mask, q_values, np.nan)
    best_r, best_c = np.unravel_index(np.nanargmax(masked_q), (env.rows, env.cols))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Left panel: Actual Minesweeper Board
    board_bg = np.where(obs >= 0, 0.92, 0.72)
    ax1.imshow(board_bg, cmap="gray", vmin=0, vmax=1)
    for r in range(env.rows):
        for c in range(env.cols):
            cell = obs[r, c]
            label = "?" if cell < 0 else ("" if cell == 0 else str(cell))
            if (r, c) == (best_r, best_c):
                label = "[X]"
                color = "red"
            else:
                color = "black" if cell > 0 else "dimgray"
            ax1.text(c, r, label, ha="center", va="center", fontsize=10, fontweight="bold", color=color)

    ax1.set_title(f"Minesweeper Board (Next Choice [X] at ({best_r}, {best_c}))")
    ax1.set_xticks(range(env.cols))
    ax1.set_yticks(range(env.rows))

    # Right panel: Q-Value Heatmap
    heatmap = ax2.imshow(masked_q, cmap="RdYlGn")
    for r in range(env.rows):
        for c in range(env.cols):
            if not np.isnan(masked_q[r, c]):
                ax2.text(c, r, f"{masked_q[r, c]:.2f}", ha="center", va="center", fontsize=8)

    plt.colorbar(heatmap, ax=ax2, fraction=0.046, pad=0.04, label="Predicted Q-Value")
    ax2.set_title("DQN Q-Value Heatmap (Green = Safe, Red = Mine Risk)")
    ax2.set_xticks(range(env.cols))
    ax2.set_yticks(range(env.rows))

    plt.tight_layout()
    plt.savefig("approach_b_dqn/board_and_heatmap.png", dpi=150)
    plt.close()
    print("Saved approach_b_dqn/board_and_heatmap.png")


def plot_training_curves(csv_path="approach_b_dqn/training_metrics.csv"):
    episodes, win_rates, losses = [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row["episode"]))
            win_rates.append(float(row["rolling_win_rate_pct"]))
            losses.append(float(row["episode_avg_loss"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(episodes, win_rates, color="tab:blue", linewidth=1.5)
    ax1.set_title("Rolling Win Rate Over Training")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Win Rate (%)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(episodes, losses, color="tab:red", linewidth=1.2, alpha=0.8)
    ax2.set_title("Average Huber Loss Over Training")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Huber Loss")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("approach_b_dqn/training_curves.png", dpi=150)
    plt.close()
    print("Saved approach_b_dqn/training_curves.png")


if __name__ == "__main__":
    plot_board_and_heatmap()
    plot_training_curves()
