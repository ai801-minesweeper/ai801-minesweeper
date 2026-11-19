"""
Approach B -- guessing penalty for reward shaping.

Per Wang & Lei's design (cited in our lit review), a logically-avoidable
guess should be penalized even if it happens to pay off, since we want
the agent to prefer information-backed moves over lucky clicks. Our
base environment reward doesn't distinguish the two -- a +1-per-cell
reward for a flood-fill looks the same whether the agent got there by
deduction or by luck.

This reuses Approach A's logic_solver.solve() to determine, BEFORE each
move, which cells were provably safe. If the agent clicks a cell that
wasn't in that safe set (while a safe set existed), it was a guess --
apply the penalty regardless of outcome. If no deterministic move
existed at all, a guess was unavoidable, so no penalty applies.
"""

from approach_a_heuristic.logic_solver import solve


def was_avoidable_guess(env, obs, action: tuple[int, int]) -> bool:
    """
    Args:
        env: the MinesweeperEnv instance, used only for to_logic_input()
             -- call this BEFORE env.step(action), since it needs the
             pre-move observation.
        obs: the observation just before this action is taken.
        action: the (row, col) the agent is about to play.

    Returns:
        True if a safe move existed and the agent didn't take it
        (an avoidable guess) -- False if the action itself was proven
        safe, or if no deterministic move existed at all (a forced
        guess, not a mistake).
    """
    logic_input = env.to_logic_input(obs)
    safe_cells, _ = solve(logic_input)

    if not safe_cells:
        return False  # no deterministic move existed -- guessing was unavoidable

    return action not in safe_cells


def apply_guessing_penalty(base_reward: float, is_avoidable_guess: bool,
                            penalty: float = 0.5) -> float:
    """
    Subtract `penalty` from the environment's base reward if this move
    was an avoidable guess. Matches Wang & Lei's -0.5 guessing penalty
    by default, though the team may want to tune this relative to our
    reward scale (base rewards here run roughly 1-100, not the smaller
    scale their paper likely used -- worth revisiting if this penalty
    turns out too small to matter, or too large and discourages ALL
    guessing including forced ones elsewhere in the reward flow).
    """
    if is_avoidable_guess:
        return base_reward - penalty
    return base_reward
