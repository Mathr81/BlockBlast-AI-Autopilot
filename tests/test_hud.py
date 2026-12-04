import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from blockblast_game.game_env import BlockGameEnv
from run_autopilot import update_hud


def test_hud_shows_score_record_and_combo(monkeypatch):
    env = BlockGameEnv(render_mode=None)
    gs = env.game_state
    saved = []
    monkeypatch.setattr(gs, "save_score", saved.append)  # ne pas toucher high_score.txt
    gs.highest_score = 100

    update_hud(env, 50, 3, "+2 LIGNES")
    assert (gs.score, gs.highest_score, gs.combos[1]) == (50, 100, 3)
    assert gs.combos[0][-2:] == ["+2 LIGNES", "COMBO 3"]

    update_hud(env, 150, 0, "COMBO 3 PERDU")
    assert gs.highest_score == 150 and saved == [150]
    assert gs.combos[0][-1] == "COMBO 0"

    for i in range(20):
        update_hud(env, 150, i, "x")
    assert len(gs.combos[0]) <= 9  # panneau borné
