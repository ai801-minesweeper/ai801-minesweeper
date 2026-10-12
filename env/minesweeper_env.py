"""
Shared Minesweeper environment.

Both Approach A (heuristic/CSP) and Approach B (DQN+CNN) consume this
class.

Observation format: an (R, C) numpy array where:
    -1  = unopened
    -2  = flagged
    0-8 = opened, showing adjacent mine count
"""

import numpy as np

PRESETS = {
    "beginner": {"rows": 9, "cols": 9, "mines": 10},
    "intermediate": {"rows": 16, "cols": 16, "mines": 40},
    "expert": {"rows": 16, "cols": 30, "mines": 99},
}


class MinesweeperEnv:
    def __init__(self, preset: str = "beginner", seed: int | None = None):
        config = PRESETS[preset]
        self.rows = config["rows"]
        self.cols = config["cols"]
        self.num_mines = config["mines"]
        self.rng = np.random.default_rng(seed)

        self._mine_layout = None   # (R, C) bool array, True = mine. None until first click.
        self._adjacency = None     # (R, C) int array, mine count per cell. Built alongside mines.
        self._revealed = None      # (R, C) bool array, True = cell has been opened
        self._flagged = None      # (R, C) bool array, True = cell is flagged
        self.done = False
        self.won = False
        self._first_click_done = False

    def reset(self) -> np.ndarray:
        """
        Start a new episode. Mines are NOT placed yet — that happens on
        the first call to step(), once we know which cell to protect.
        """
        self._mine_layout = None
        self._adjacency = None
        self._revealed = np.zeros((self.rows, self.cols), dtype=bool)
        self._flagged = np.zeros((self.rows, self.cols), dtype=bool)
        self.done = False
        self.won = False
        self._first_click_done = False
        return self.get_observation()

    def _place_mines(self, safe_row: int, safe_col: int) -> None:
        """
        Place mines randomly, excluding safe_row/safe_col AND all of its
        neighbors (the classic "safe first click" rule, guarantees an
        opening flood-fill rather than a single revealed digit).
        Called internally on the first step(), never directly.
        """
        safe_cells = set()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = safe_row + dr, safe_col + dc
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    safe_cells.add((r, c))

        all_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in safe_cells
        ]

        # Guard: if the board is so small num_mines can't fit outside
        # the safe zone, this will raise — worth knowing immediately
        # during testing rather than silently placing fewer mines.
        if self.num_mines > len(all_cells):
            raise ValueError(
                f"Cannot place {self.num_mines} mines: only "
                f"{len(all_cells)} cells available outside the safe zone."
            )

        chosen = self.rng.choice(len(all_cells), size=self.num_mines, replace=False)
        mine_positions = [all_cells[i] for i in chosen]

        self._mine_layout = np.zeros((self.rows, self.cols), dtype=bool)
        for r, c in mine_positions:
            self._mine_layout[r, c] = True

        self._adjacency = self._compute_adjacency()

    def _compute_adjacency(self) -> np.ndarray:
        """Count adjacent mines for every cell, vectorized via padding + shifts."""
        padded = np.zeros((self.rows + 2, self.cols + 2), dtype=int)
        padded[1:-1, 1:-1] = self._mine_layout.astype(int)

        counts = np.zeros((self.rows, self.cols), dtype=int)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                counts += padded[1 + dr: 1 + dr + self.rows, 1 + dc: 1 + dc + self.cols]
        return counts

    def get_observation(self) -> np.ndarray:
        """
        Player-visible board: -1 unopened, -2 flagged, 0-8 revealed count.
        Safe to call even before mines are placed (everything shows -1).
        """
        obs = np.full((self.rows, self.cols), -1, dtype=int)
        obs[self._flagged] = -2
        if self._adjacency is not None:
            obs[self._revealed] = self._adjacency[self._revealed]
        return obs

    def _flood_fill(self, row: int, col: int) -> None:
        """
        Reveal (row, col), and if it has zero adjacent mines, recursively
        reveal all its neighbors too (cascading outward until hitting
        cells with a nonzero count, which act as the "border").
        Uses an explicit stack rather than recursion to avoid Python's
        recursion limit on large empty regions (matters most on expert).
        """
        stack = [(row, col)]
        while stack:
            r, c = stack.pop()
            if self._revealed[r, c] or self._flagged[r, c]:
                continue
            self._revealed[r, c] = True
            if self._adjacency[r, c] == 0:
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            if not self._revealed[nr, nc] and not self._flagged[nr, nc]:
                                stack.append((nr, nc))

    def step(self, action: tuple[int, int]):
        """
        Reveal the cell at `action` = (row, col).

        Reward:
            +100  clearing all non-mine cells (win)
            -100  detonating a mine (loss)
            +1.0 * number of newly-revealed cells otherwise (rewards
                  flood-fill cascades more than single safe clicks)

        Returns (observation, reward, done, info). info["outcome"] is
        "win", "loss", or "in_progress".
        """
        if self.done:
            raise RuntimeError("step() called after episode ended; call reset() first.")

        row, col = action
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Action {action} is out of bounds for a "
                              f"{self.rows}x{self.cols} board.")

        if self._flagged[row, col]:
            return self.get_observation(), 0.0, False, {"outcome": "in_progress"}

        if not self._first_click_done:
            self._place_mines(row, col)
            self._first_click_done = True

        if self._mine_layout[row, col]:
            self._revealed[row, col] = True
            self.done = True
            self.won = False
            return self.get_observation(), -100.0, True, {"outcome": "loss"}

        revealed_before = self._revealed.sum()
        self._flood_fill(row, col)
        newly_revealed = self._revealed.sum() - revealed_before

        total_safe_cells = self.rows * self.cols - self.num_mines
        if self._revealed.sum() == total_safe_cells:
            self.done = True
            self.won = True
            return self.get_observation(), 100.0, True, {"outcome": "win"}

        return self.get_observation(), float(newly_revealed), False, {"outcome": "in_progress"}

    def get_action_mask(self) -> np.ndarray:
        """True = legal action (not yet revealed, not flagged)."""
        return ~self._revealed & ~self._flagged

    def to_cnn_input(self, observation: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_logic_input(self, observation: np.ndarray) -> dict:
        raise NotImplementedError

    def render(self) -> None:
        raise NotImplementedError
