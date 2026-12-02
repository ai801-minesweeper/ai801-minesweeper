"""Regression tests for SM's solver decisions."""

from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from env.minesweeper_env import MinesweeperEnv

from .solver import choose_move


def observed_board(cells, mine_count):
    observation = np.array(cells)
    env = Mock(spec=MinesweeperEnv)
    env.rows, env.cols = observation.shape
    env.num_mines = mine_count
    env.done = False
    env.get_action_mask.return_value = observation == -1
    env.to_logic_input.side_effect = lambda board: MinesweeperEnv.to_logic_input(env, board)
    return env, observation


class SolverTests(TestCase):
    def test_opens_at_the_center(self):
        env = MinesweeperEnv(seed=801)
        self.assertEqual(choose_move(env, env.reset()), ((4, 4), "opening"))

    def test_subtracts_a_confirmed_flag(self):
        env, observation = observed_board([[1, -2], [-1, -1]], mine_count=1)
        self.assertEqual(choose_move(env, observation), ((1, 0), "deduction"))

    def test_excludes_a_mine_proved_by_one_clue(self):
        env, observation = observed_board([[1, -1, -1]], mine_count=1)
        self.assertEqual(choose_move(env, observation), ((0, 2), "deduction"))

    def test_finds_safe_cell_by_subset_subtraction(self):
        env, observation = observed_board([[1, 1, 1], [-1, -1, -1]], mine_count=1)
        self.assertEqual(choose_move(env, observation, state_limit=1), ((1, 0), "deduction"))

    def test_mine_budget_proves_a_cell_beyond_the_frontier_safe(self):
        env, observation = observed_board([[1, -1, -1], [-1, -1, -1]], mine_count=1)
        self.assertEqual(choose_move(env, observation), ((0, 2), "deduction"))

    def test_picks_a_legal_guess_when_deduction_stalls(self):
        env, observation = observed_board([[1, -1], [-1, -1]], mine_count=1)
        cell, method = choose_move(env, observation)
        self.assertTrue(env.get_action_mask()[cell])
        self.assertEqual(method, "probability")

    def test_picks_a_legal_fallback_when_search_hits_its_limit(self):
        env, observation = observed_board([[1, -1], [-1, -1]], mine_count=1)
        cell, method = choose_move(env, observation, state_limit=1)
        self.assertTrue(env.get_action_mask()[cell])
        self.assertEqual(method, "fallback")
