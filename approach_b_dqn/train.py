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
    epsilon_decay_episodes: int = 1500,
    guess_penalty: float = 4.5,
    log_every: int = 500,
    diagnostic_every: int = 5000,
    checkpoint_path: str = "approach_b_dqn/beginner_model.pt"
):
    env = MinesweeperEnv(preset=preset)
    obs = env.reset()
    rows, cols = obs.shape

    agent = DoubleDQNAgent(rows=rows, cols=cols, use_onehot=True)

    eps_start, eps_end = 1.0, 0.05
    recent_wins = deque(maxlen=log_every)
    recent_losses = deque(maxlen=log_every)
    total_moves = 0

    for ep in range(1, num_episodes + 1):
        obs = env.reset()
        epsilon = max(eps_end, eps_start - (ep / max(1, epsilon_decay_episodes)) * (eps_start - eps_end))
        done = False
        first_move = True

        while not done:
            cnn_state = env.to_cnn_input(obs)
            mask = env.get_action_mask()

            if first_move:
                r, c = rows // 2, cols // 2
                first_move = False
            else:
                r, c = agent.select_action(cnn_state, mask, epsilon)

            blind_guess = (not first_move) and is_isolated_guess(obs, r, c)
            next_obs, reward, done, info = env.step((r, c))

            if blind_guess and not done:
                reward -= guess_penalty

            next_cnn = env.to_cnn_input(next_obs)
            next_mask = env.get_action_mask()

            flat_action = r * cols + c
            agent.memory.push(cnn_state, flat_action, reward, next_cnn, done, next_mask)
            loss_val = agent.train_step()
            if loss_val is not None:
                recent_losses.append(loss_val)

            obs = next_obs
            total_moves += 1

        won = 1 if info.get("outcome") == "win" else 0
        recent_wins.append(won)

        if ep % log_every == 0:
            win_rate = (sum(recent_wins) / len(recent_wins)) * 100.0
            avg_loss = np.mean(recent_losses) if recent_losses else 0.0
            avg_moves = total_moves / ep
            print(
                f"Episode {ep:6d} | epsilon {epsilon:.3f} | "
                f"win rate (last {log_every}): {win_rate:4.1f}% | "
                f"avg loss: {avg_loss:7.3f} | total moves: {total_moves:,} | "
                f"avg moves/ep: {avg_moves:.1f}"
            )

    if checkpoint_path:
        torch.save(agent.policy_net.state_dict(), checkpoint_path)
    return agent
