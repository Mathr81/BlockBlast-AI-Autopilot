"""Tests hors-ligne de l'agent Grand Maître.  python -m pytest tests"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autopilot.planner import plan_entire_turn_sequence, simulate_local_placement
from agents.grandmaster_agent import (
    FAMILIES, GrandmasterAgent, get_piece, grid_to_mask, mask_to_grid, search_turn,
)


def _shape(rows):
    s = np.zeros((5, 5), dtype=np.int8)
    a = np.array(rows)
    s[:a.shape[0], :a.shape[1]] = a
    return s


def test_bitboard_placement_matches_list_simulation():
    rng = random.Random(0)
    for _ in range(300):
        grid = [[int(rng.random() < 0.45) for _ in range(8)] for _ in range(8)]
        if any(all(r) for r in grid) or any(all(col) for col in zip(*grid)):
            continue  # une ligne déjà pleine n'existe jamais en jeu
        p = rng.choice(rng.choice(FAMILIES))
        g = grid_to_mask(grid)
        for m, lines, r, c in p.placements:
            if g & m:
                continue
            ng = g | m
            full = 0
            for L in lines:
                if ng & L == L:
                    full |= L
            expected, _ = simulate_local_placement(grid, p.form, r, c)
            assert mask_to_grid(ng & ~full) == expected


def test_fit_anchors_matches_bruteforce():
    rng = random.Random(1)
    for _ in range(200):
        grid = [[int(rng.random() < 0.55) for _ in range(8)] for _ in range(8)]
        free = ((1 << 64) - 1) ^ grid_to_mask(grid)
        for fam in FAMILIES:
            for p in fam:
                brute = sum(1 for m, _, _, _ in p.placements if not (m & ~free))
                assert p.fit_anchors(free).bit_count() == brute


def test_plan_is_legal_and_uses_each_slot_once():
    grid = np.zeros((8, 8), dtype=np.int8)
    grid[7, :7] = 1
    shapes = [_shape([[1]]), _shape([[1, 1], [1, 1]]), _shape([[1, 1, 1]])]
    plan = plan_entire_turn_sequence(grid, shapes, GrandmasterAgent(), "Grand Maitre")
    assert sorted(p[0] for p in plan) == [0, 1, 2]
    g = grid.tolist()
    for _, r, c, form in plan:
        assert all(not (form[i][j] and g[r + i][c + j])
                   for i in range(len(form)) for j in range(len(form[0])))
        g, _ = simulate_local_placement(g, form, r, c)


def test_finds_the_only_order_that_works():
    # Grille pleine sauf (0,0) : la 1x1 doit passer d'abord (efface ligne 0 + colonne 0),
    # ce qui libère la place du 1x5.
    grid = np.ones((8, 8), dtype=np.int8)
    grid[0, 0] = 0
    shapes = [_shape([[1, 1, 1, 1, 1]]), _shape([[1]]), None]
    plan = GrandmasterAgent().plan_turn(grid, shapes)
    assert [p[0] for p in plan] == [1, 0]


def test_empty_slots_and_no_fit():
    full = np.ones((8, 8), dtype=np.int8)
    assert GrandmasterAgent().plan_turn(full, [_shape([[1]]), None, np.zeros((5, 5))]) == []
    assert GrandmasterAgent().plan_turn(np.zeros((8, 8)), [None, None, None]) == []


def test_search_reports_partial_when_stuck():
    grid = np.ones((8, 8), dtype=np.int8)
    grid[0, 0] = 0
    grid[0, 1] = 0
    pieces = [get_piece([[1]]), get_piece([[1, 1, 1]])]
    leaves, placed = search_turn(grid_to_mask(grid), pieces, 0, 0)
    assert placed == 1 and leaves
