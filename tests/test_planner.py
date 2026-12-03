"""Tests hors-ligne du planificateur (pas besoin de téléphone).  python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import autopilot.planner as planner
from agents.master_tactician_agent import MasterTacticianAgent, _grid_mask


def _shape(rows):
    s = np.zeros((5, 5), dtype=np.int8)
    a = np.array(rows)
    s[:a.shape[0], :a.shape[1]] = a
    return s


def test_tacticien_uses_its_own_evaluation(monkeypatch):
    # Le nom renvoyé par select_agent() doit déclencher evaluate_grid_ultimate_v4
    agent = MasterTacticianAgent(16)
    calls = []
    monkeypatch.setattr(agent, "evaluate_grid_ultimate_v4",
                        lambda *a, **k: calls.append(1) or 0.0)
    grid = np.zeros((8, 8), dtype=np.int8)
    planner.plan_entire_turn_sequence(grid, [_shape([[1]])], agent, "Tacticien Personnalise")
    assert calls


def test_full_sequence_beats_partial_even_with_low_score(monkeypatch):
    # Une séquence complète doit gagner même si son score < pénalité de séquence partielle
    monkeypatch.setattr(planner, "evaluate_grid_with_agent", lambda *a, **k: -1e9)
    grid = np.zeros((8, 8), dtype=np.int8)
    shapes = [_shape([[1, 1, 1, 1, 1]]), _shape([[1]]), _shape([[1, 1], [1, 1]])]
    plan = planner.plan_entire_turn_sequence(grid, shapes, MasterTacticianAgent(16), "x")
    assert len(plan) == 3


def test_partial_sequence_when_board_blocks_a_piece():
    grid = np.ones((8, 8), dtype=np.int8)
    grid[0, 0] = 0  # une seule case libre : seule la pièce 1x1 passe
    shapes = [_shape([[1, 1]]), _shape([[1]]), _shape([[1, 1, 1]])]
    plan = planner.plan_entire_turn_sequence(grid, shapes, MasterTacticianAgent(16),
                                             "Tacticien Personnalise")
    assert [p[0] for p in plan][:1] == [1]


def test_can_fit_shape_bitmask_matches_bruteforce():
    rng = np.random.default_rng(0)
    agent = MasterTacticianAgent(16)
    for _ in range(200):
        g = (rng.random((8, 8)) < 0.6).astype(int).tolist()
        for shape in agent.UNIQUE_CANONICAL_SHAPES:
            h, w = len(shape), len(shape[0])
            brute = any(all(not (shape[i][j] and g[r + i][c + j])
                            for i in range(h) for j in range(w))
                        for r in range(9 - h) for c in range(9 - w))
            assert agent._can_fit_shape(g, shape) == brute
            assert agent._can_fit_shape(_grid_mask(g), shape) == brute
