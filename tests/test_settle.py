import os
import time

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


class _Client:
    last_frame = None


def test_smart_sleep_stops_early_once_stable(monkeypatch):
    client = _Client(); client.last_frame = _screen()
    monkeypatch.setattr(ra, "check_revive", lambda sc: False)
    t0 = time.perf_counter()
    assert ra.smart_sleep(client, 3.0, "x", False, ready=lambda sc: b"k", min_delay=0.1) == "NORMAL"
    assert time.perf_counter() - t0 < 1.0
    t0 = time.perf_counter()
    ra.smart_sleep(client, 0.5, "x", False, ready=lambda sc: None, min_delay=0.1)
    assert time.perf_counter() - t0 >= 0.5  # jamais stable : attente complète
