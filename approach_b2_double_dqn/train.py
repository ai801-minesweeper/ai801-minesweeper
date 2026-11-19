"""
Approach B -- training loop. Ties MinesweeperEnv, DQNAgent, and
ReplayBuffer together: play episodes, decay epsilon over time,
periodically sync the target network, and track win rate so you can
see whether the agent is actually improving.

Run as a module from the project root:
    python -m approach_b2_double_dqn.train
"""

import torch

from env.minesweeper_env import MinesweeperEnv
from approach_b2_double_dqn.agent import DQNAgent, ReplayBuffer
from approach_b2_double_dqn.reward_shaping import was_avoidable_guess, apply_guessing_penalty

# Board dims per preset -- needed up front since DQNAgent's network
# shape depends on them (see model.py's fully-convolutional design).
PRESET_DIMS = {
    "beginner": (9, 9),
    "intermediate": (16, 16),
    "expert": (16, 30),
}


def run_diagnostic_episode(agent: DQNAgent, preset: str, print_board: bool = True) -> dict:
    """
    Play ONE episode with epsilon=0 (pure greedy -- always the network's
    best move, no randomness) and optionally print the board at the
    end. This is for visually sanity-checking that the agent is making
    real decisions, not a performance metric -- a single game's outcome
    is too noisy to judge training progress from alone; use the logged
    win_rate in history for that instead.

    Call this periodically during a long training run (e.g. every few
    hundred episodes) so you can watch qualitative behavior change --
    e.g. does it stop clicking cells immediately next to a revealed 0
    that's already obviously safe, does it start avoiding obvious mine
    patterns, etc.
    """
    rows, cols = PRESET_DIMS[preset]
    env = MinesweeperEnv(preset=preset)
    obs = env.reset()
    done = False
    moves = []
    while not done:
        cnn_in = env.to_cnn_input(obs)
        mask = env.get_action_mask()
        action = agent.select_action(cnn_in, mask, epsilon=0.0)
        obs, reward, done, info = env.step(action)
        moves.append(action)

    if print_board:
        print(f"--- Diagnostic greedy episode ({preset}) ---")
        print(f"Outcome: {info['outcome']} after {len(moves)} moves")
        env.render()
        print()

    return {"outcome": info["outcome"], "num_moves": len(moves)}


def train(
    preset: str = "beginner",
    num_episodes: int = 2000,
    batch_size: int = 64,
    buffer_capacity: int = 50_000,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_episodes: int = 1500,
    target_update_every: int = 20,       # episodes
    log_every: int = 50,                 # episodes
    diagnostic_every: int | None = None, # episodes; None disables it
    checkpoint_path: str | None = None,
    guessing_penalty: float | None = None,  # e.g. 0.5; None disables it
    double_dqn: bool = False,
):
    """
    Returns the trained DQNAgent and a dict of training history
    (win rate and average loss per logging interval) for plotting.

    guessing_penalty: if set, subtracts this amount from the reward any
        time the agent clicks a cell that wasn't PROVABLY safe while a
        safe cell existed elsewhere (see reward_shaping.py). This adds
        one extra logic_solver.solve() call per move, which is cheap
        for beginner/intermediate but may slow down expert-board
        training noticeably -- worth timing a short test run before
        committing to a long one if that's a concern.

    double_dqn: if True, use Double DQN's target computation (see
        agent.py) instead of vanilla DQN. Worth testing once reward
        shaping (guessing_penalty) has been tuned and its own ceiling
        found -- keep this as a separate experiment rather than
        changing it at the same time as guessing_penalty, so you know
        which change is responsible for any difference you see.
    """
    rows, cols = PRESET_DIMS[preset]
    env = MinesweeperEnv(preset=preset)
    agent = DQNAgent(rows=rows, cols=cols, double_dqn=double_dqn)
    buffer = ReplayBuffer(capacity=buffer_capacity)

    history = {"episode": [], "win_rate": [], "avg_loss": [], "total_moves": []}
    recent_outcomes = []   # rolling window for win-rate logging
    recent_losses = []
    total_moves = 0        # cumulative across the whole run, for timing estimates

    for episode in range(1, num_episodes + 1):
        # Linear epsilon decay: epsilon_start -> epsilon_end over
        # epsilon_decay_episodes, then held flat at epsilon_end.
        progress = min(episode / epsilon_decay_episodes, 1.0)
        epsilon = epsilon_start + progress * (epsilon_end - epsilon_start)

        obs = env.reset()
        done = False
        while not done:
            cnn_in = env.to_cnn_input(obs)
            mask = env.get_action_mask()
            action = agent.select_action(cnn_in, mask, epsilon)

            if guessing_penalty is not None:
                is_guess = was_avoidable_guess(env, obs, action)

            next_obs, reward, done, info = env.step(action)

            if guessing_penalty is not None:
                reward = apply_guessing_penalty(reward, is_guess, guessing_penalty)

            next_cnn_in = env.to_cnn_input(next_obs)
            next_mask = env.get_action_mask()

            buffer.push(cnn_in, action, reward, next_cnn_in, done, next_mask)
            obs = next_obs
            total_moves += 1

            loss = agent.train_step(buffer, batch_size=batch_size)
            if loss is not None:
                recent_losses.append(loss)

        recent_outcomes.append(1 if info.get("outcome") == "win" else 0)

        if episode % target_update_every == 0:
            agent.update_target_network()

        if episode % log_every == 0:
            win_rate = sum(recent_outcomes) / len(recent_outcomes)
            avg_loss = sum(recent_losses) / len(recent_losses) if recent_losses else float("nan")
            history["episode"].append(episode)
            history["win_rate"].append(win_rate)
            history["avg_loss"].append(avg_loss)
            history["total_moves"].append(total_moves)
            avg_moves_per_ep = total_moves / episode
            print(f"Episode {episode:5d} | epsilon {epsilon:.3f} | "
                  f"win rate (last {len(recent_outcomes)}): {win_rate:.1%} | "
                  f"avg loss: {avg_loss:.3f} | "
                  f"total moves: {total_moves:,} | "
                  f"avg moves/ep: {avg_moves_per_ep:.1f}")
            recent_outcomes = []
            recent_losses = []

        if diagnostic_every and episode % diagnostic_every == 0:
            run_diagnostic_episode(agent, preset, print_board=True)

        # Periodic checkpoint -- saves progress every `log_every`
        # episodes, not just at the very end, so a crash, sleep, or any
        # other interruption during a long run doesn't lose everything.
        # Overwrites the same file each time (not one file per
        # checkpoint) to avoid filling your disk on a very long run.
        if checkpoint_path and episode % log_every == 0:
            torch.save(agent.policy_net.state_dict(), checkpoint_path)

    print(f"\nTraining complete: {num_episodes} episodes, "
          f"{total_moves:,} total moves "
          f"({total_moves / num_episodes:.1f} moves/episode average).")

    if checkpoint_path:
        torch.save(agent.policy_net.state_dict(), checkpoint_path)
        print(f"Saved final model weights to {checkpoint_path}")

    return agent, history


if __name__ == "__main__":
    # Final configuration from our tuning sweep: Double DQN plus a
    # guessing penalty of 4.5 (penalties of 0, 0.5, 1.5, 3.0 and 4.5
    # were tried on vanilla DQN first; gains flattened out near 4.5).
    # Beginner board, original 1,500-episode epsilon decay. On a
    # CPU-only machine this takes a few hours.
    train(
        preset="beginner",
        num_episodes=30000,
        epsilon_decay_episodes=1500,
        guessing_penalty=4.5,
        double_dqn=True,
        log_every=500,
        diagnostic_every=5000,
        checkpoint_path="approach_b2_double_dqn/beginner_model_double_dqn.pt",
    )
