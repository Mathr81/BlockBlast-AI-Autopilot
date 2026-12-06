import os
import time
import types

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import cv2
import numpy as np

import run_autopilot as ra
from autopilot.vision import capture_and_extract

SHOT = os.path.join(os.path.dirname(__file__), "fixtures", "score_3536184_7804255.jpg")


def _screen():
    return cv2.resize(cv2.imread(SHOT), (1084, 2412))


def test_screen_settled_needs_the_expected_grid():
    sc = _screen()
    grid, _, _ = capture_and_extract(sc)
    assert ra.screen_settled(grid, need_hand=False)(sc) is not None
    other = grid.copy(); other[0, 0] ^= 1
    assert ra.screen_settled(other, need_hand=False)(sc) is None


def test_screen_settled_tolerates_only_extra_cells(monkeypatch):
    seen = np.zeros((8, 8), dtype=np.int8); seen[7, :] = 1; seen[3, 3] = 1
    hand = [np.zeros((5, 5), dtype=np.int8)] * 3
    monkeypatch.setattr(ra, "capture_and_extract", lambda sc: (seen, hand, None))
    monkeypatch.setattr(ra, "extract_cells", lambda img: (seen > 0, seen > 0))
    sc = np.zeros((2412, 1084, 3), dtype=np.uint8)
    fading = seen.copy(); fading[7, :] = 0  # ligne effacée encore visible à l'écran
    assert ra.screen_settled(fading, need_hand=False)(sc) is None
    r = ra.screen_settled(fading, need_hand=False, allow_extra=True)
    assert r(sc) is not None and r.extra == 8
    missing = fading.copy(); missing[0, 0] = 1  # attendue pleine, vue vide : jamais tolérée
    assert ra.screen_settled(missing, need_hand=False, allow_extra=True)(sc) is None


def test_text_over_empty_cells_is_neither_extra_nor_missing(monkeypatch):
    lit = np.zeros((8, 8), dtype=bool); lit[1, 1:7] = True   # « Combo 234 » sur la ligne 1
    hand = [np.zeros((5, 5), dtype=np.int8)] * 3
    monkeypatch.setattr(ra, "capture_and_extract", lambda sc: (lit.astype(np.int8), hand, None))
    monkeypatch.setattr(ra, "extract_cells", lambda img: (lit, np.zeros((8, 8), dtype=bool)))
    sc = np.zeros((2412, 1084, 3), dtype=np.uint8)
    r = ra.screen_settled(np.zeros((8, 8)), need_hand=False)  # vérification stricte
    assert r(sc) is not None and r.extra == 0


class _Client:
    last_frame = None


def test_smart_sleep_stops_early_once_stable(monkeypatch):
    client = _Client(); client.last_frame = _screen()
    monkeypatch.setattr(ra, "check_revive", lambda sc: False)
    t0 = time.perf_counter()
    assert ra.smart_sleep(client, 3.0, "x", False, ready=lambda sc: b"k", min_delay=0.1) == "READY"
    assert time.perf_counter() - t0 < 1.0
    t0 = time.perf_counter()
    ra.smart_sleep(client, 0.5, "x", False, ready=lambda sc: None, min_delay=0.1)
    assert time.perf_counter() - t0 >= 0.5  # jamais stable : attente complète


def test_targets_free_waits_for_the_target_cells_only(monkeypatch):
    seen = np.zeros((8, 8), dtype=bool); seen[5, :] = True  # ligne 5 encore allumée (effacement)
    monkeypatch.setattr(ra, "extract_cells", lambda img: (seen, seen))
    sc = np.zeros((2412, 1084, 3), dtype=np.uint8)
    assert ra.targets_free([[1, 1]], 0, 0)(sc) is not None        # cases libres ailleurs : on pose
    r = ra.targets_free([[1], [1]], 4, 3)                          # (4,3) libre, (5,3) encore pleine
    assert r(sc) is None and r.why == {"1 visee(s) encore pleine(s)": 1}


def test_dump_frame_respects_the_budget(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(ra, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setitem(ra.DUMP, "left", 1)
    sc = np.zeros((2412, 1084, 3), dtype=np.uint8)
    g = np.zeros((8, 8), dtype=np.int8)
    ra.dump_frame(sc, g, g, "pose", lit=1)
    ra.dump_frame(sc, g, g, "pose", lit=1)  # budget épuisé : rien
    d = tmp_path / ra.LOG_DIR / f"frames_{ra.RUN_ID}"
    assert len(list(d.glob("*.jpg"))) == 1
    rec = json.loads((d / "index.jsonl").read_text(encoding="utf-8"))
    assert rec["tag"] == "pose" and rec["expect"][0] == "00000000"


def test_extract_cells_tells_text_from_blocks():
    from autopilot.vision import extract_cells
    img = np.full((800, 800, 3), 40, dtype=np.uint8)          # fond sombre, cases de 100 px
    img[0:100, 0:100] = (0, 200, 230)                         # (0,0) bloc jaune uni
    img[0:100, 100:200:10] = 255                              # (0,1) traits blancs : texte
    img[0:100, 101:200:10] = 255; img[0:100, 102:200:10] = 255
    img[0:100, 103:200:10] = 255; img[0:100, 104:200:10] = 255
    lit, block = extract_cells(img)
    assert lit[0, 0] and block[0, 0]
    assert lit[0, 1] and not block[0, 1]
    assert not lit[5, 5] and not block[5, 5]


def test_find_play_button_on_the_end_screen_only():
    from autopilot.control import find_play_button
    end = cv2.resize(cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "end_best_score.jpg")),
                     (1084, 2412))
    x, y = find_play_button(end)
    assert x == 541 and 1600 <= y <= 1740
    assert find_play_button(_screen()) is None  # écran de partie


def test_play_again_taps_replay_then_waits_for_the_game(monkeypatch):
    end = cv2.resize(cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "end_best_score.jpg")),
                     (1084, 2412))
    client = types.SimpleNamespace(last_frame=end)
    taps = []

    def tap(c, x, y):
        taps.append((x, y)); c.last_frame = _screen()  # le jeu repart

    monkeypatch.setattr(ra, "send_tap", tap)
    assert ra.play_again(client, timeout=5) is True
    assert len(taps) == 1 and taps[0][0] == 541

    client.last_frame = _screen()  # pas d'écran de fin : aucun tap, échec
    assert ra.play_again(client, timeout=0.5) is False and len(taps) == 1
