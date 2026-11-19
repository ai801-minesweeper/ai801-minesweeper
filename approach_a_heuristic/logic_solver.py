"""
Approach A — propositional logic engine using subset-difference resolution.

Two rules, applied repeatedly until no more progress can be made:

  1. Single-point: if a constraint's count == 0, all its neighbors are
     safe. If count == number of neighbors, all neighbors are mines.

  2. Subset-difference: if constraint A's neighbor set is a SUBSET of
     constraint B's neighbor set, then the cells in (B - A) contain
     exactly (B.count - A.count) mines. This often produces a new,
     smaller constraint that triggers further single-point deductions
     -- e.g. if B.count - A.count == 0, every cell in (B - A) is safe,
     even though neither A nor B alone could prove that.

This resolves every deduction possible without guessing. When it can't
make further progress, hand off to probability_solver.py.
"""


def _apply_single_point(constraints: dict) -> tuple[set, set]:
    """One pass of the single-point rule across all current constraints."""
    safe_cells = set()
    mine_cells = set()
    for neighbors, count in constraints.items():
        if count == 0:
            safe_cells.update(neighbors)
        elif count == len(neighbors):
            mine_cells.update(neighbors)
    return safe_cells, mine_cells


def _apply_subset_difference(constraints: dict) -> dict:
    """
    One pass of subset-difference resolution. Returns NEW constraints
    derived from pairs where one neighbor set is a subset of another.
    Does not modify the input dict.
    """
    new_constraints = {}
    items = list(constraints.items())
    for neighbors_a, count_a in items:
        for neighbors_b, count_b in items:
            if neighbors_a == neighbors_b:
                continue
            if neighbors_a.issubset(neighbors_b):
                diff_cells = neighbors_b - neighbors_a
                diff_count = count_b - count_a
                if diff_cells and 0 <= diff_count <= len(diff_cells):
                    new_constraints[frozenset(diff_cells)] = diff_count
    return new_constraints


def solve(logic_input: dict) -> tuple[set, set]:
    """
    Run single-point + subset-difference resolution to a fixpoint.

    Args:
        logic_input: output of MinesweeperEnv.to_logic_input() --
            {(row, col): {"count": int, "unopened_neighbors": [(r,c), ...]}}

    Returns:
        (safe_cells, mine_cells): sets of (row, col) coordinates that
        are PROVEN safe / proven mines. Does not guess -- if both sets
        are empty, no deterministic move exists.
    """
    constraints = {
        frozenset(c["unopened_neighbors"]): c["count"]
        for c in logic_input.values()
    }

    all_safe = set()
    all_mines = set()

    changed = True
    while changed:
        changed = False

        safe, mines = _apply_single_point(constraints)
        new_safe = safe - all_safe
        new_mines = mines - all_mines
        if new_safe or new_mines:
            all_safe |= new_safe
            all_mines |= new_mines
            changed = True

        derived = _apply_subset_difference(constraints)
        for neighbors, count in derived.items():
            if neighbors not in constraints:
                constraints[neighbors] = count
                changed = True

    return all_safe, all_mines


def get_next_deterministic_move(logic_input: dict) -> tuple[int, int] | None:
    """Convenience wrapper: one safe cell to click, or None if stuck."""
    safe_cells, _ = solve(logic_input)
    if safe_cells:
        return next(iter(safe_cells))
    return None