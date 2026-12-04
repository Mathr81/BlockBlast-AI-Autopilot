import numpy as np

from autopilot.vision import game_over_possible


def test_no_game_over_on_empty_grid():
    # Juste après un All Clear : toute pièce rentre, le vert vu à l'écran n'est pas un Revive
    assert not game_over_possible(np.zeros((8, 8), dtype=np.int8))


def test_game_over_possible_when_3x3_cannot_fit():
    g = np.zeros((8, 8), dtype=np.int8)
    g[::2, ::2] = 1  # damier lâche : aucune zone 3x3 libre
    assert game_over_possible(g)


def test_unknown_grid_keeps_detection():
    assert game_over_possible(None)
