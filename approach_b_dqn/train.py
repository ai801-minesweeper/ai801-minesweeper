import csv
import os
from collections import deque
import numpy as np
import torch

from env.minesweeper_env import MinesweeperEnv
from approach_b_dqn.agent import DoubleDQNAgent


def is_isolated_guess(obs: np.ndarray, r: int, c: int) -> bool:
    rows, cols = obs.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and obs[nr, nc] >= 0:
                return False
    return True


def train(
    preset: str = "beginner",
    num_episodes: int = 30000,
    epsilon_decay_episodes: int = 2000,
    guess_penalty: float = 0.6,
    log_every: int = 500,
    diagnostic_every: int = 5000,
    checkpoint_path: str = "approach_b_dqn/beginner_model.pt",
    csv_log_path: str = "approach_b_dqn/training_metrics.csv"
):
    env = MinesweeperEnv(preset=preset)
    obs = env.reset()
    rows, cols = obs.shape

    agent = DoubleDQNAgent(rows=rows, cols=cols, use_onehot=True)

    eps_start, eps_end = 1.0, 0.01
    recent_wins = deque(maxlen=log_every)
    recent_losses = deque(maxlen=log_every)
    total_moves = 0
    cumulative_wins = 0

    if csv_log_path:
        os.makedirs(os.path.dirname(csv_log_path) or ".", exist_ok=True)
        csv_file = open(csv_log_path, mode="w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "episode",
            "epsilon",
            "won",
            "rolling_win_rate_pct",
            "cumulative_win_rate_pct",
            "episode_moves",
            "episode_reward",
            "episode_avg_loss"
        ])
    else:
        csv_file = None
        csv_writer = None

    try:
        for ep in range(1, num_episodes + 1):
            obs = env.reset()
            epsilon = max(eps_end, eps_start - (ep / max(1, epsilon_decay_episodes)) * (eps_start - eps_end))
            done = False
            first_move = True
            ep_moves = 0
            ep_reward = 0.0
            ep_losses = []

            while not done:
                cnn_state = env.to_cnn_input(obs)
                mask = env.get_action_mask()

                if first_move:
                    r, c = rows // 2, cols // 2
                else:
                    r, c = agent.select_action(cnn_state, mask, epsilon)

                blind_guess = (not first_move) and is_isolated_guess(obs, r, c)
                next_obs, raw_reward, done, info = env.step((r, c))

                outcome = info.get("outcome")
                if outcome == "loss":
                    shaped_reward = -1.0
                elif outcome == "win":
                    shaped_reward = 1.0
                else:
                    shaped_reward = -0.3 if blind_guess else 0.3

                next_cnn = env.to_cnn_input(next_obs)
                next_mask = env.get_action_mask()

                if not first_move:
                    flat_action = r * cols + c
                    agent.memory.push(cnn_state, flat_action, shaped_reward, next_cnn, done, next_mask)
                    loss_val = agent.train_step()
                    if loss_val is not None:
                        recent_losses.append(loss_val)
                        ep_losses.append(loss_val)

                first_move = False
                obs = next_obs
                total_moves += 1
                ep_moves += 1
                ep_reward += shaped_reward

            won = 1 if info.get("outcome") == "win" else 0
            recent_wins.append(won)
            cumulative_wins += won

            rolling_win_rate = (sum(recent_wins) / len(recent_wins)) * 100.0
            cum_win_rate = (cumulative_wins / ep) * 100.0
            ep_avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

            if csv_writer is not None:
                csv_writer.writerow([
                    ep,
                    round(epsilon, 4),
                    won,
                    round(rolling_win_rate, 2),
                    round(cum_win_rate, 2),
                    ep_moves,
                    round(ep_reward, 2),
                    round(ep_avg_loss, 4)
                ])

            if ep % log_every == 0:
                if csv_file is not None:
                    csv_file.flush()
                avg_loss = np.mean(recent_losses) if recent_losses else 0.0
                avg_moves = total_moves / ep
                print(
                    f"Episode {ep:6d} | epsilon {epsilon:.3f} | "
                    f"win rate (last {log_every}): {rolling_win_rate:4.1f}% | "
                    f"avg loss: {avg_loss:7.4f} | total moves: {total_moves:,} | "
                    f"avg moves/ep: {avg_moves:.1f}"
                )
    finally:
        if csv_file is not None:
            csv_file.close()

    if checkpoint_path:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        torch.save(agent.policy_net.state_dict(), checkpoint_path)
    return agent
