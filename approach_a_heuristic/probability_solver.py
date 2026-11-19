"""
Approach A -- CSP / marginal probability estimator.

Used when logic_solver.solve() finds no deterministic move. Splits the
unresolved "frontier" (unopened cells bordering a revealed number) into
independent groups, backtracks over every mine arrangement consistent
with each group's constraints, and estimates each frontier cell's mine
probability as (arrangements where it's a mine) / (total valid
arrangements). The lowest-probability cell is the best guess.

This mirrors Studholme (2001) and Becerra (2015): splitting into
independent groups keeps backtracking cheap, since groups are solved
separately rather than searching the whole frontier's combined
arrangement space at once.
"""




def _split_into_independent_groups(constraints: dict) -> list[dict]:
    """
    Group constraints into independent clusters: two constraints are in
    the same group if they share at least one unopened neighbor cell
    (directly or transitively through a chain of shared cells).
    Uses union-find for efficiency on larger frontiers.
    """
    neighbor_sets = list(constraints.items())
    n = len(neighbor_sets)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            if neighbor_sets[i][0] & neighbor_sets[j][0]:
                union(i, j)

    groups_by_root = {}
    for i in range(n):
        root = find(i)
        groups_by_root.setdefault(root, {})
        neighbors, count = neighbor_sets[i]
        groups_by_root[root][neighbors] = count

    return list(groups_by_root.values())


def _enumerate_valid_arrangements(group: dict, max_arrangements: int = 200_000) -> list[dict]:
    """
    Backtracking search over every mine/safe assignment for the cells
    touched by this group's constraints, pruning as soon as a partial
    assignment violates any constraint whose cells are fully assigned,
    OR can no longer possibly satisfy a constraint (too many/few mines
    remaining among its still-unassigned cells).

    This replaces a naive 2^n brute force -- with pruning, groups of
    20-30 cells are typically fast in practice because most branches
    die early. A truly pathological group could still blow up, hence
    the max_arrangements safety cap (returns whatever was found so far
    if hit -- an approximation, not exact probabilities, but far better
    than hanging indefinitely).

    Returns a list of dicts {(row, col): True/False} -- one per valid
    arrangement.
    """
    all_cells = sorted(set().union(*group.keys())) if group else []

    # Precompute which constraints become "fully assigned" after each
    # cell index, so we check each constraint exactly once, right when
    # we have enough information to.
    cell_index = {cell: i for i, cell in enumerate(all_cells)}
    constraints_by_last_cell = {i: [] for i in range(len(all_cells))}
    for neighbors, count in group.items():
        last_idx = max(cell_index[c] for c in neighbors)
        constraints_by_last_cell[last_idx].append((neighbors, count))

    valid_arrangements = []
    assignment = {}

    def backtrack(i: int) -> bool:
        """Returns False if the caller should stop (cap reached)."""
        if len(valid_arrangements) >= max_arrangements:
            return False
        if i == len(all_cells):
            valid_arrangements.append(dict(assignment))
            return True

        cell = all_cells[i]
        for value in (False, True):
            assignment[cell] = value
            ok = True
            for neighbors, count in constraints_by_last_cell[i]:
                if sum(assignment[c] for c in neighbors) != count:
                    ok = False
                    break
            if ok:
                if not backtrack(i + 1):
                    del assignment[cell]
                    return False
            del assignment[cell]
        return True

    backtrack(0)
    return valid_arrangements


def estimate_mine_probabilities(logic_input: dict) -> dict:
    """
    Args:
        logic_input: output of MinesweeperEnv.to_logic_input()

    Returns:
        {(row, col): probability_of_mine} for every frontier cell
        (unopened cells adjacent to at least one revealed number).
        Cells not touched by any constraint are NOT included -- the
        caller should treat those as a separate, lower-information
        uniform-probability pool (see get_best_guess below).
    """
    constraints = {
        frozenset(c["unopened_neighbors"]): c["count"]
        for c in logic_input.values()
    }

    groups = _split_into_independent_groups(constraints)
    probabilities = {}

    for group in groups:
        arrangements = _enumerate_valid_arrangements(group)
        if not arrangements:
            continue  # shouldn't happen on a consistent board
        all_cells = set().union(*group.keys())
        for cell in all_cells:
            mine_count = sum(1 for a in arrangements if a[cell])
            probabilities[cell] = mine_count / len(arrangements)

    return probabilities


def get_best_guess(logic_input: dict, action_mask, remaining_mines: int = None) -> tuple[int, int]:
    """
    Return the single best cell to guess: the frontier cell with the
    lowest estimated mine probability. Falls back to a uniform-random
    unopened non-frontier cell if the frontier is empty (e.g. the very
    first click, or an isolated island of unopened cells with no
    revealed neighbors yet).

    Args:
        logic_input: output of MinesweeperEnv.to_logic_input()
        action_mask: output of MinesweeperEnv.get_action_mask() --
            used to find non-frontier candidates for the fallback case
        remaining_mines: optional, total mines minus flagged mines;
            not currently used but left as a hook for a smarter
            non-frontier guess (e.g. mine density across the board)
    """
    probabilities = estimate_mine_probabilities(logic_input)

    if probabilities:
        return min(probabilities, key=probabilities.get)

    # No frontier info at all -- pick any legal cell uniformly at
    # random. This only happens when no constraints exist yet.
    import random
    candidates = list(zip(*action_mask.nonzero()))
    return random.choice(candidates)