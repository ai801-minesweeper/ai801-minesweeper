"""
Shared Minesweeper environment.

Both Approach A (heuristic/CSP) and Approach B (DQN+CNN) consume this
class. The interface below is the contract — if it needs to change,
flag it to the team before editing, since both agents build against it.

Observation format: an (R, C) numpy array where:
    -1  = unopened
    -2  = flagged
    0-8 = opened, showing adjacent mine count
"""

import numpy as np

# Board presets from the proposal
PRESETS = {
    "beginner": {"rows": 9, "cols": 9, "mines": 10},
    "intermediate": {"rows": 16, "cols": 16, "mines": 40},
    "expert": {"rows": 16, "cols": 30, "mines": 99},
}


class MinesweeperEnv:
    def __init__(self, preset: str = "beginner", seed: int | None = None):
        """Set up board dimensions and mine count from a preset name."""
        config = PRESETS[preset]
        self.rows = config["rows"]
        self.cols = config["cols"]
        self.num_mines = config["mines"]
        self.rng = np.random.default_rng(seed)

        self._mine_layout = None   # latent true state, hidden from agents
        self._revealed = None
        self._flagged = None
        self.done = False
        self.won = False

    def reset(self) -> np.ndarray:
        """
        Start a new episode. Mines are NOT placed until the first click,
        so the player's first move is never a loss (standard Minesweeper rule).
        Returns the initial observation (all unopened).
        """
        raise NotImplementedError

    def step(self, action: tuple[int, int]) -> tuple[np.ndarray, float, bool, dict]:
        """
        Apply an action (row, col) — reveal that cell.

        Returns:
            observation: (R, C) array, current visible state
            reward: float, per the reward function below
            done: bool, True if game ended (win or loss)
            info: dict, extra diagnostics (e.g. {"outcome": "win"/"loss"})

        Reward function (from proposal):
            +100 for clearing all non-mine cells (win)
            -100 for detonating a mine (loss)
            +1.0 * delta_opened for each safe reveal
        """
        raise NotImplementedError

    def get_action_mask(self) -> np.ndarray:
        """
        Boolean mask, shape (R, C). True = legal action (unrevealed cell),
        False = illegal (already revealed). Prevents agents from
        wasting actions on opened cells.
        """
        raise NotImplementedError

    def get_observation(self) -> np.ndarray:
        """Current player-visible board state (not the hidden mine layout)."""
        raise NotImplementedError

    def to_cnn_input(self, observation: np.ndarray) -> np.ndarray:
        """
        Convert the raw observation into a numeric tensor shape for the
        DQN/CNN (Approach B). E.g. normalize values, add channel dim.
        Approach B should call this rather than feeding raw observation
        straight into the network.
        """
        raise NotImplementedError

    def to_logic_input(self, observation: np.ndarray) -> dict:
        """
        Convert the raw observation into whatever symbolic/constraint
        representation Approach A's solver expects (e.g. a dict of
        clue-cell -> unopened-neighbor constraints).
        """
        raise NotImplementedError

    def render(self) -> None:
        """Optional: print/plot the board for debugging."""
        raise NotImplementedError
