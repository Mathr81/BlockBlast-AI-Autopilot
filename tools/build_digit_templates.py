"""
build_digit_templates.py — Construit autopilot/digits.npz depuis des captures annotées.

Usage :  python tools/build_digit_templates.py cap.png:3487384:7804255 cap2.png:3519832:7804255 ...
(capture plein écran ou bandeau du haut 1084 px de large ; score ; meilleur score)
Capture sans scrcpy :  adb exec-out screencap -p > cap.png
Si la police du jeu change, refaire des captures et relancer ce script.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autopilot.score_reader import TEMPLATES_PATH, glyphs  # noqa: E402

BAND_Y0 = 150  # les fixtures de test ne gardent que le bandeau y=150..520


def load_screen(path):
    img = cv2.imread(path)
    if img.shape[0] < 1000:  # bandeau : on le replace dans un écran vide
        full = np.zeros((2412, 1084, 3), np.uint8)
        full[BAND_Y0:BAND_Y0 + img.shape[0]] = img
        img = full
    return cv2.resize(img, (1084, 2412)) if img.shape[:2] != (2412, 1084) else img


def main():
    all_g, all_l = [], []
    for arg in sys.argv[1:]:
        path, score, best = arg.rsplit(":", 2)
        screen = load_screen(path)
        for field, value in (("score", score), ("best", best)):
            gs = glyphs(screen, field)
            if len(gs) != len(value):
                sys.exit(f"{path} {field}: {len(gs)} chiffres trouvés pour '{value}'")
            all_g += gs
            all_l += [int(c) for c in value]
    missing = set(range(10)) - set(all_l)
    if missing:
        sys.exit(f"chiffres absents des captures : {sorted(missing)}")
    np.savez_compressed(TEMPLATES_PATH, glyphs=np.array(all_g), labels=np.array(all_l, np.int8))
    print(f"{len(all_l)} gabarits -> {TEMPLATES_PATH}")


if __name__ == "__main__":
    main()
