"""
Approach B -- DQN agent: wraps MinesweeperCNN with epsilon-greedy action
selection, a replay buffer, and a target network (standard DQN
stabilization trick -- without it, training tends to oscillate/diverge
because the network is chasing a constantly-shifting target).
"""

import random
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from approach_b2_double_dqn.model import MinesweeperCNN


class ReplayBuffer:
    """
    Stores past (state, action, reward, next_state, done, next_mask)
    transitions and samples random batches from them for training.

    Random sampling (rather than training on experiences in the order
    they happened) breaks the correlation between consecutive moves in
    the same game, which is what makes DQN training stable enough to
    converge at all.
    """

    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_mask):
        """
        Args:
            state, next_state: (C, R, C) arrays from to_cnn_input()
            action: (row, col) tuple
            reward: float
            done: bool
            next_mask: (R, C) bool array from get_action_mask(), the
                mask for next_state -- needed at training time to know
                which next-state actions were legal when computing the
                target Q-value.
        """
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size: int):
        """Returns a random batch as torch tensors, ready for training."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            list(actions),  # kept as (row, col) tuples; indexed manually below
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
            torch.tensor(np.array(next_masks), dtype=torch.bool),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, rows: int, cols: int, in_channels: int = 3,
                 lr: float = 1e-4, gamma: float = 0.99, device: str = "cpu",
                 double_dqn: bool = False):
        """
        Args:
            rows, cols: board dimensions this agent is trained for
                (remember -- one model per board size, per our
                fully-convolutional design in model.py).
            gamma: discount factor for future rewards.
            double_dqn: if True, use Double DQN's target computation
                (policy net SELECTS the best next action, target net
                EVALUATES it) instead of vanilla DQN (same network does
                both). Decoupling select/evaluate reduces the
                overestimation bias vanilla DQN is known for -- worth
                trying if training plateaus and you suspect inflated
                Q-values rather than insufficient exploration.
        """
        self.rows = rows
        self.cols = cols
        self.gamma = gamma
        self.device = device
        self.double_dqn = double_dqn

        self.policy_net = MinesweeperCNN(in_channels).to(device)
        self.target_net = MinesweeperCNN(in_channels).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # target network is never trained directly

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)

    def select_action(self, cnn_input: np.ndarray, action_mask: np.ndarray,
                       epsilon: float) -> tuple[int, int]:
        """
        Epsilon-greedy action selection.

        Args:
            cnn_input: (C, R, C) array from env.to_cnn_input()
            action_mask: (R, C) bool array from env.get_action_mask()
                -- True = legal move
            epsilon: probability of picking a random legal move instead
                of the network's best guess. Should start near 1.0
                early in training (explore) and decay toward ~0.05 over
                time (exploit what's been learned).

        Returns:
            (row, col) -- guaranteed to be a legal move per action_mask.
        """
        legal_cells = list(zip(*action_mask.nonzero()))
        if not legal_cells:
            raise RuntimeError("select_action called with no legal moves available.")

        if random.random() < epsilon:
            return random.choice(legal_cells)

        with torch.no_grad():
            x = torch.tensor(cnn_input, dtype=torch.float32).unsqueeze(0).to(self.device)
            q_values = self.policy_net(x).squeeze(0).cpu().numpy()  # (R, C)

        # Mask illegal actions so argmax never picks them, even if the
        # network happens to rate an already-revealed cell highly.
        masked_q = np.where(action_mask, q_values, -np.inf)
        best_flat_idx = np.argmax(masked_q)
        row, col = np.unravel_index(best_flat_idx, masked_q.shape)
        return int(row), int(col)

    def update_target_network(self) -> None:
        """
        Copy policy network weights into the target network. Call this
        periodically during training (e.g. every N episodes) -- not
        every step, or the target becomes just as unstable as the
        policy net and defeats the point of having it separate.
        """
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def train_step(self, replay_buffer: ReplayBuffer, batch_size: int = 64) -> float:
        """
        Sample a batch from the replay buffer and perform one gradient
        update. Returns the loss value (useful for logging/plotting
        training progress).

        Returns None if the buffer doesn't have enough experiences yet
        to fill a batch.
        """
        if len(replay_buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = \
            replay_buffer.sample(batch_size)
        states = states.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        next_masks = next_masks.to(self.device)

        # Q(s, a) for the action actually taken in each transition.
        q_values = self.policy_net(states)  # (batch, R, C)
        row_idx = torch.tensor([a[0] for a in actions])
        col_idx = torch.tensor([a[1] for a in actions])
        batch_idx = torch.arange(len(actions))
        predicted_q = q_values[batch_idx, row_idx, col_idx]

        # Target: reward + gamma * Q_target(s', a'*), masked to only
        # consider legal next actions, zeroed out for terminal
        # transitions (no future reward after the episode ends).
        #
        # Vanilla DQN picks a'* AND evaluates it with the same network
        # (target_net) -- this tends to systematically overestimate
        # Q-values, since argmax over a noisy estimate is biased high.
        #
        # Double DQN decouples the two steps: policy_net SELECTS which
        # action looks best, target_net only EVALUATES that specific
        # action's value. Using two different networks for select vs.
        # evaluate removes most of that correlated bias.
        with torch.no_grad():
            flat_next_masks = next_masks.view(len(actions), -1)
            no_legal_moves = ~flat_next_masks.any(dim=1)  # e.g. a just-won board

            if self.double_dqn:
                next_q_policy = self.policy_net(next_states).view(len(actions), -1)
                masked_policy_q = next_q_policy.masked_fill(~flat_next_masks, float("-inf"))
                best_actions = masked_policy_q.argmax(dim=1)  # selection: policy_net

                next_q_target = self.target_net(next_states).view(len(actions), -1)
                max_next_q = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            else:
                next_q_values = self.target_net(next_states).view(len(actions), -1)
                masked_next_q = next_q_values.masked_fill(~flat_next_masks, float("-inf"))
                max_next_q = masked_next_q.max(dim=1).values

            # Guard against a next_state with zero legal moves (can
            # happen right at a win, where every cell is revealed) --
            # treat its value as 0 rather than -inf/garbage.
            max_next_q = torch.where(no_legal_moves, torch.zeros_like(max_next_q), max_next_q)
            target_q = rewards + self.gamma * max_next_q * (1 - dones)

        loss = F.smooth_l1_loss(predicted_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()
