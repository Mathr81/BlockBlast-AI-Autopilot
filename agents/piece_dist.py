"""
piece_dist.py — Distribution des pièces mesurée sur le vrai jeu (tools/piece_stats.py).

Chaque orientation est tirée selon sa fréquence observée ; une main (3 pièces) ne répète
presque jamais une forme dans le vrai jeu : une main tirée avec répétition n'est gardée
qu'avec la probabilité qui redonne le taux de répétition observé.
"""
import json
import os

from agents.grandmaster_agent import get_piece

DIST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "piece_dist.json")


class RealPieces:
    def __init__(self, path=DIST_PATH):
        with open(path) as fh:
            d = json.load(fh)
        self.pieces = [get_piece(form) for form, _ in d["orientations"]]
        tot = sum(c for _, c in d["orientations"])
        self.p = [c / tot for _, c in d["orientations"]]
        cum, self.cum = 0.0, []
        for x in self.p:
            cum += x
            self.cum.append(cum)
        # q = P(répétition) en tirage indépendant ; keep tel que q*keep / (q*keep + 1-q) = observé
        distinct = sum(a * b * (1 - a - b) for i, a in enumerate(self.p)
                       for j, b in enumerate(self.p) if i != j)
        q, r = 1 - distinct, d["repeat_rate"]
        self.keep = min(1.0, r * (1 - q) / (q * (1 - r))) if q > 0 else 1.0

    def piece(self, rng):
        x = rng.random()
        for p, c in zip(self.pieces, self.cum):
            if x < c:
                return p
        return self.pieces[-1]

    def hand(self, rng):
        while True:
            h = [self.piece(rng) for _ in range(3)]
            if len({p.key for p in h}) == 3 or rng.random() < self.keep:
                return h
