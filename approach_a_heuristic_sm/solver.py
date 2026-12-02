"""Approach A variant that conditions guesses on the board's mine total."""

from collections import Counter, defaultdict
from math import comb

from approach_a_heuristic.logic_solver import solve


class _SearchLimitReached(Exception):
    """A frontier component exceeded the search budget."""


def _component_counts(constraints, state_limit):
    """Count valid layouts and per-cell mine occurrences by total mines."""
    clues_by_cell = defaultdict(list)
    for index, cells in enumerate(constraints):
        for cell in cells:
            clues_by_cell[cell].append(index)

    cells = sorted(clues_by_cell, key=lambda cell: (-len(clues_by_cell[cell]), cell))
    remaining = [len(cells) for cells in constraints]
    required = list(constraints.values())
    layouts = Counter()
    mine_occurrences = {cell: Counter() for cell in cells}
    assigned_mines = []
    visited = 0

    def visit(index):
        nonlocal visited
        visited += 1
        if visited > state_limit:
            raise _SearchLimitReached
        if index == len(cells):
            mine_count = len(assigned_mines)
            layouts[mine_count] += 1
            for cell in assigned_mines:
                mine_occurrences[cell][mine_count] += 1
            return

        cell = cells[index]
        clues = clues_by_cell[cell]
        for clue in clues:
            remaining[clue] -= 1
        for is_mine in (0, 1):
            for clue in clues:
                required[clue] -= is_mine
            if all(0 <= required[clue] <= remaining[clue] for clue in clues):
                if is_mine:
                    assigned_mines.append(cell)
                visit(index + 1)
                if is_mine:
                    assigned_mines.pop()
            for clue in clues:
                required[clue] += is_mine
        for clue in clues:
            remaining[clue] += 1

    visit(0)
    return layouts, mine_occurrences


def _components(constraints):
    by_cell = defaultdict(set)
    for cells in constraints:
        for cell in cells:
            by_cell[cell].add(cells)

    pending = set(constraints)
    while pending:
        group = {}
        queue = [pending.pop()]
        while queue:
            cells = queue.pop()
            group[cells] = constraints[cells]
            for cell in cells:
                connected = pending.intersection(by_cell[cell])
                pending.difference_update(connected)
                queue.extend(connected)
        yield group


def _combine(left, right, budget):
    combined = Counter()
    for left_mines, left_count in left.items():
        for right_mines, right_count in right.items():
            if left_mines + right_mines <= budget:
                combined[left_mines + right_mines] += left_count * right_count
    return combined


def _mine_weights(constraints, candidates, budget, state_limit):
    groups = [_component_counts(group, state_limit) for group in _components(constraints)]
    frontier = set().union(*constraints)
    outside = candidates - frontier
    outside_count = len(outside)
    # Each frontier layout is weighted by the ways to place its leftover mines.
    outside_layouts = {n: comb(outside_count, n) for n in range(min(outside_count, budget) + 1)}

    prefix = [{0: 1}]
    for layouts, _ in groups:
        prefix.append(_combine(prefix[-1], layouts, budget))
    total = _combine(prefix[-1], outside_layouts, budget)[budget]
    if not total:
        raise ValueError("visible clues and mine total have no joint solution")

    weights = {}
    if outside:
        outside_mine_weight = sum(
            count * comb(outside_count - 1, budget - mines - 1)
            for mines, count in prefix[-1].items()
            if 1 <= budget - mines <= outside_count
        )
        weights.update(dict.fromkeys(outside, outside_mine_weight))

    suffix = outside_layouts
    for index in range(len(groups) - 1, -1, -1):
        layouts, occurrences = groups[index]
        other_layouts = _combine(prefix[index], suffix, budget)
        for cell, mine_counts in occurrences.items():
            weights[cell] = sum(count * other_layouts[budget - n] for n, count in mine_counts.items())
        suffix = _combine(layouts, suffix, budget)
    return weights, total


def choose_move(env, observation, *, state_limit=100_000):
    """Return a legal reveal and its method for the current observation.

    Any flags in the observation must mark confirmed mines. The search
    limit applies separately to each connected frontier region.
    """
    candidates = {(int(row), int(col)) for row, col in zip(*env.get_action_mask().nonzero())}
    if env.done or not candidates:
        raise ValueError("no reveal is available")

    if (observation == -1).all():
        return (env.rows // 2, env.cols // 2), "opening"

    flagged = {(int(row), int(col)) for row, col in zip(*(observation == -2).nonzero())}
    clues = env.to_logic_input(observation)
    for (row, col), clue in clues.items():
        clue["count"] -= sum(abs(row - r) <= 1 and abs(col - c) <= 1 for r, c in flagged)

    safe, mines = solve(clues)
    legal_safe = safe & candidates
    if legal_safe:
        return min(legal_safe), "deduction"

    candidates -= mines
    budget = env.num_mines - len(flagged) - len(mines)
    constraints = {
        frozenset(clue["unopened_neighbors"]) - mines:
            clue["count"] - len(mines.intersection(clue["unopened_neighbors"]))
        for clue in clues.values()
    }
    constraints.pop(frozenset(), None)
    try:
        weights, _ = _mine_weights(constraints, candidates, budget, state_limit)
    except _SearchLimitReached:
        # Use visible local mine densities if exact enumeration exceeds the budget.
        local_risk = dict.fromkeys(candidates, budget / len(candidates))
        frontier_risk = {}
        for cells, count in constraints.items():
            for cell in cells:
                frontier_risk[cell] = max(frontier_risk.get(cell, 0), count / len(cells))
        local_risk.update(frontier_risk)
        return min(candidates, key=lambda cell: (local_risk[cell], cell)), "fallback"

    cell = min(candidates, key=lambda cell: (weights[cell], cell))
    return cell, "probability" if weights[cell] else "deduction"
