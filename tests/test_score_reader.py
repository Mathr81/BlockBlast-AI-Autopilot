import os

import cv2
import numpy as np

from autopilot.score_reader import read_scores

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _screen(name):
    """Bandeau du haut (y=150..520) d'une vraie capture, replacé dans un écran 1084x2412."""
    band = cv2.imread(os.path.join(FIX, name))
    screen = np.full((2412, 1084, 3), (150, 80, 60), np.uint8)
    screen[150:150 + band.shape[0]] = band
    return screen


def test_reads_real_captures_including_glow():
    for name in os.listdir(FIX):
        if name.startswith("score_"):
            score, best = map(int, name[6:-4].split("_"))
            assert read_scores(_screen(name)) == (score, best), name


def test_unreadable_screen_gives_none():
    blank = np.full((2412, 1084, 3), (150, 80, 60), np.uint8)
    assert read_scores(blank) == (None, None)
