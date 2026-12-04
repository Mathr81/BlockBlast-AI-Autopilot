"""
score_reader.py — Lit le score et le meilleur score affichés en haut de l'écran.

Chiffres isolés par couleur (score : blanc ; meilleur score : orange, à droite de la
couronne), découpés en composantes connexes, normalisés en 32x32 puis comparés à des
gabarits (`digits.npz`, construits depuis de vraies captures par tools/build_digit_templates.py).
Renvoie None si la lecture n'est pas sûre (animation, écran de pub, etc.).
"""
import os

import cv2
import numpy as np

# Zones sur l'écran redimensionné en 1084x2412 : (y0, y1, x0, x1)
SCORE_BOX = (330, 520, 40, 1044)
BEST_BOX = (160, 250, 155, 760)   # à droite de la couronne
GLYPH = 32
MIN_IOU = 0.6                      # en dessous, chiffre non reconnu -> lecture rejetée
TEMPLATES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "digits.npz")


WHITE_THRESHOLDS = (185, 240)       # 240 : écarte le halo lumineux qui entoure parfois le losange


def _mask(band, field, thr=185):
    if field == "score":
        return (band.min(axis=2) > thr).astype(np.uint8)            # blanc
    b, g, r = cv2.split(band)
    return ((r > 200) & (g > 100) & (b < 140)).astype(np.uint8)     # orange


def glyphs(screen, field, thr=185):
    """Chiffres de la zone `field` ('score' | 'best'), de gauche à droite, en 32x32 booléens."""
    y0, y1, x0, x1 = SCORE_BOX if field == "score" else BEST_BOX
    m = _mask(screen[y0:y1, x0:x1], field, thr)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes = [st[i, :4] for i in range(1, n) if st[i, 4] > 30]
    if not boxes:
        return []
    hmax = max(b[3] for b in boxes)
    boxes = sorted((b for b in boxes if b[3] >= 0.6 * hmax), key=lambda b: b[0])  # pas les étincelles
    out = []
    for x, y, w, h in boxes:
        g = m[y:y + h, x:x + w] * 255
        nw = max(1, round(w * GLYPH / h))
        if nw > GLYPH:  # composante trop large : deux chiffres collés ou parasite
            return []
        g = cv2.resize(g, (nw, GLYPH), interpolation=cv2.INTER_AREA)
        pad = (GLYPH - nw) // 2
        canvas = np.zeros((GLYPH, GLYPH), np.uint8)
        canvas[:, pad:pad + nw] = g
        out.append(canvas > 127)
    return out


_templates = None


def _load():
    global _templates
    if _templates is None:
        d = np.load(TEMPLATES_PATH)
        _templates = (d["glyphs"], d["labels"])
    return _templates


def classify(glyph):
    """(chiffre, IoU) du gabarit le plus proche."""
    tpl, labels = _load()
    inter = np.logical_and(tpl, glyph).sum(axis=(1, 2))
    union = np.logical_or(tpl, glyph).sum(axis=(1, 2))
    iou = inter / np.maximum(union, 1)
    k = int(np.argmax(iou))
    return int(labels[k]), float(iou[k])


def read_number(screen, field):
    """Valeur entière affichée, ou None si la lecture n'est pas fiable."""
    for thr in (WHITE_THRESHOLDS if field == "score" else (None,)):
        gs = glyphs(screen, field, thr)
        if not gs or len(gs) > 10:
            continue
        digits = []
        for g in gs:
            d, iou = classify(g)
            if iou < MIN_IOU:
                break
            digits.append(str(d))
        else:
            return int("".join(digits))
    return None


def read_scores(screen):
    """(score, meilleur score) lus sur une capture 1084x2412 (BGR) ; None si illisible."""
    return read_number(screen, "score"), read_number(screen, "best")
