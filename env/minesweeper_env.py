"""
Shared Minesweeper environment.

Both Approach A (heuristic/CSP) and Approach B (DQN+CNN) consume this
class. The interface is the contract — if it needs to change, flag it
to the team before editing, since both agents build against it.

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

        self._mine_layout = None
        self._adjacency = None
        self._revealed = None
        self._flagged = None
        self.done = False
        self.won = False
        self._first_click_done = False

    def reset(self) -> np.ndarray:
        self._mine_layout = None
        self._adjacency = None
        self._revealed = np.zeros((self.rows, self.cols), dtype=bool)
        self._flagged = np.zeros((self.rows, self.cols), dtype=bool)
        self.done = False
        self.won = False
        self._first_click_done = False
        return self.get_observation()

    def _place_mines(self, safe_row: int, safe_col: int) -> None:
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
            # Clicking a flagged cell is a no-op rather than an error —
            # agents should check get_action_mask(), but this keeps
            # step() safe if they don't.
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
        """
        Convert the raw observation into a multi-channel tensor for the
        DQN/CNN (Approach B): shape (3, R, C), float32.

        Channel 0 — revealed count, normalized to [0, 1] (0-8 -> /8).
                    0 everywhere else (unopened or flagged).
        Channel 1 — unopened mask (1.0 where unopened, else 0.0).
        Channel 2 — flagged mask (1.0 where flagged, else 0.0).

        One-hot-by-channel rather than feeding raw -2/-1/0-8 values
        directly, since a CNN would otherwise treat -2 as "very
        negative" rather than as a distinct categorical state — these
        are category labels, not an ordered quantity.

        SKETCH — talk to Guillermo before finalizing. Alternatives he
        might prefer: a single normalized channel instead of three,
        a different count scale, or padding to a fixed max board size
        so one network handles all three presets.
        """
        revealed_count = np.where(observation >= 0, observation, 0) / 8.0
        unopened_mask = (observation == -1).astype(np.float32)
        flagged_mask = (observation == -2).astype(np.float32)
        return np.stack([revealed_count, unopened_mask, flagged_mask]).astype(np.float32)

    def to_logic_input(self, observation: np.ndarray) -> dict:
        """
        Convert the raw observation into constraint form for Approach A
        (heuristic/CSP): a dict mapping each revealed numbered cell to
        its still-unopened neighbors —

            {(row, col): {"count": int, "unopened_neighbors": [(r, c), ...]}}

        Only revealed cells with count > 0 AND at least one unopened
        neighbor are included — fully-satisfied or interior cells add
        no information to a solver and are left out.

        SKETCH — talk to Shrushti before finalizing. She may want
        flagged neighbors factored into "count" already (i.e. count
        of REMAINING unflagged mines among neighbors, not raw count),
        or a different structure entirely depending on her solver design.
        """
        constraints = {}
        for r in range(self.rows):
            for c in range(self.cols):
                if observation[r, c] <= 0:
                    continue  # unopened, flagged, or a revealed 0 (no info)
                unopened_neighbors = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            if observation[nr, nc] == -1:
                                unopened_neighbors.append((nr, nc))
                if unopened_neighbors:
                    constraints[(r, c)] = {
                        "count": int(observation[r, c]),
                        "unopened_neighbors": unopened_neighbors,
                    }
        return constraints

    def render(self) -> None:
        """
        Print a simple text view of the board. Unopened cells show '.',
        flagged cells show 'F', revealed cells show their count (blank
        for 0), and mines are only shown if the game has already ended
        in a loss (so this doesn't leak mine locations mid-game).
        """
        obs = self.get_observation()
        show_mines = self.done and not self.won
        lines = []
        for r in range(self.rows):
            row_chars = []
            for c in range(self.cols):
                if show_mines and self._mine_layout[r, c]:
                    row_chars.append("*")
                elif obs[r, c] == -1:
                    row_chars.append(".")
                elif obs[r, c] == -2:
                    row_chars.append("F")
                elif obs[r, c] == 0:
                    row_chars.append(" ")
                else:
                    row_chars.append(str(obs[r, c]))
            lines.append(" ".join(row_chars))
        print("\n".join(lines))