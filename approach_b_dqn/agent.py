import random
from collections import deque
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from approach_b_dqn.model import MinesweeperDQN


class ReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool, next_mask: np.ndarray):
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, ns, d, nm = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d, dtype=np.float32),
            np.array(nm, dtype=bool)
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DoubleDQNAgent:
    """
    Double DQN Agent with Action Masking, Huber Loss, and Low Gamma
    to prevent Q-value explosion and prioritize immediate local deduction.
    """
    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        lr: float = 3e-4,
        gamma: float = 0.15,
        batch_size: int = 64,
        target_update_freq: int = 500,
        use_onehot: bool = True
    ):
        self.rows = rows
        self.cols = cols
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = MinesweeperDQN(rows, cols, use_onehot=use_onehot).to(self.device)
        self.target_net = MinesweeperDQN(rows, cols, use_onehot=use_onehot).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer()
        self.steps = 0

    def select_action(self, cnn_state: np.ndarray, action_mask: np.ndarray, epsilon: float) -> Tuple[int, int]:
        valid_flat = np.flatnonzero(action_mask.flatten())
        if len(valid_flat) == 0:
            return (0, 0)

        if random.random() < epsilon:
            idx = int(random.choice(valid_flat))
            return (idx // self.cols, idx % self.cols)

        state_t = torch.from_numpy(cnn_state).float().unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(action_mask.flatten()).bool().unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_vals = self.policy_net(state_t, mask_t)
            idx = int(torch.argmax(q_vals, dim=1).item())

        return (idx // self.cols, idx % self.cols)

    def train_step(self) -> Optional[float]:
        if len(self.memory) < self.batch_size:
            return None

        s, a, r, ns, d, nm = self.memory.sample(self.batch_size)
        s_t = torch.from_numpy(s).to(self.device)
        a_t = torch.from_numpy(a).unsqueeze(1).to(self.device)
        r_t = torch.from_numpy(r).to(self.device)
        ns_t = torch.from_numpy(ns).to(self.device)
        d_t = torch.from_numpy(d).to(self.device)
        nm_t = torch.from_numpy(nm).view(self.batch_size, -1).to(self.device)

        current_q = self.policy_net(s_t).gather(1, a_t).squeeze(1)

        with torch.no_grad():
            next_policy_q = self.policy_net(ns_t, nm_t)
            best_next_actions = next_policy_q.argmax(dim=1, keepdim=True)
            next_target_q = self.target_net(ns_t).gather(1, best_next_actions).squeeze(1)
            next_target_q = torch.where(d_t == 1.0, torch.zeros_like(next_target_q), next_target_q)
            target_q = r_t + self.gamma * next_target_q

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())
